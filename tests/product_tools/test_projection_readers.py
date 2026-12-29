"""Two real consumers of one quantized packet, simulated using CPU tensors."""
import unittest
import torch

from test_projection_events import layer, dq, qmm, Span, Edge
from fault_injection.b3.service_projection import Projection
from fault_injection.b3.service_projection_readers import ReaderStep
from fault_injection.b3.service_qsa_prebound import READERS
from fault_injection.b3.service_worker import RECIPES


class AtConsumer(unittest.TestCase):
    def setup(self,mode,n=5):
        self.stream=7
        self.a,self.b=layer(),layer()
        spec,=(RECIPES[k] for k in READERS if RECIPES[k].mode==mode)
        self.scope=ReaderStep(spec,{'main':self.a,'index':self.b},current_stream=lambda:self.stream)
        self.x=torch.tensor([[1.,-.1],[-2.,2.],[.5,-2.],[3.,.4],[.3,7.],[6.,7.]])
        self.spans=(Span('xy',0,2),Span('z',2,3),Span('ij',3,5))
        self.q,self.s=dq(self.x)
        self.s=self.s[:,None]
        self.codes=self.q.clone()
        self.scales=self.s.clone()
        self.edges=(Edge('main',self.a,6),Edge('index',self.b,n))

    def begin(self):
        q,s=self.scope.produce(self.x,(self.q,self.s),self.spans,self.edges,self.stream)
        self.assertIs(q,self.q)
        self.assertIs(s,self.s)

    def read(self,path,op):
        e=self.edges[path=='index']
        return self.scope.consume(e.path,self.stream,op,x1=self.q[:e.rows],x2=e.module.weight,
                                  scale=e.module.weight_scale,pertoken_scale=self.s[:e.rows].view(-1))

    def test_each_reader_receives_expected_operand_once_then_sees_restored_storage(self):
        for mode in ('previous','transfer'):
            self.setup(mode)
            self.begin()
            def observe(**kw):
                x,s=kw['x1'],kw['pertoken_scale']
                self.assertEqual(x.data_ptr(),self.q.data_ptr())
                labels=self.codes[:len(x)].clone()
                multipliers=self.scales[:len(x)].flatten().clone()
                if mode=='previous':
                    self.assertEqual(s.data_ptr(),self.s.data_ptr())
                    labels[[1,4]]=labels[[0,3]]
                else:
                    self.assertNotEqual(s.data_ptr(),self.s.data_ptr())
                    multipliers[:5]*=self.scope.spec.gain
                self.assertTrue(torch.equal(x,labels) and torch.equal(s,multipliers))
                return qmm(**kw)
            for edge in self.edges:
                self.read(edge.path,observe)
                self.assertTrue(torch.equal(self.q,self.codes) and torch.equal(self.s,self.scales))
            events=self.scope.finish()['events']
            self.assertEqual(events['intact_pairs'],2)
            self.assertEqual(events['valid_rows_read'],10)
            if mode=='previous':
                self.assertEqual(events['restored_rows'],4)
                self.assertEqual(events['eligible_pairs'],4)
            else:
                self.assertEqual(events['scaled_rows'],10)

    def test_returning_a_bad_result_does_not_replay_or_keep_modified_bytes(self):
        self.setup('previous')
        self.begin()
        calls=[]
        def fail(**kw):
            calls.append(True)
            raise RuntimeError('injected operator failure')
        with self.assertRaisesRegex(RuntimeError,'operator failure'):
            self.read('main',fail)
        self.assertFalse(self.scope.uncertain)
        self.assertTrue(torch.equal(self.q,self.codes))
        self.assertEqual(len(calls),1)
        self.assertEqual(self.scope.events['failed'],1)
        self.assertFalse(self.scope.events['readers'])

    def test_unknown_stream_or_write_to_unchanged_row_blocks_recovery(self):
        for change_stream in (True,False):
            self.setup('previous')
            self.begin()
            def changed(**kw):
                if change_stream:
                    self.stream=8
                else:
                    self.q[2,0]=0
                return qmm(**kw)
            with self.assertRaisesRegex(ValueError,'READ_RESTORE'):
                self.read('main',changed)
            self.assertTrue(self.scope.uncertain)

    def test_no_reborrow_when_input_has_drifted(self):
        self.setup('previous')
        self.begin()
        self.read('main',qmm)
        self.q[1,0]=0
        with self.assertRaisesRegex(ValueError,'PAIR_DRIFT'):
            self.read('index',qmm)
        self.assertTrue(self.scope.uncertain)

    def test_no_partial_prefix_even_in_one_sequence(self):
        self.setup('transfer',4)
        self.begin()
        with self.assertRaisesRegex(ValueError,'READ_BOUNDARY'):
            self.read('index',qmm)

    def test_no_borrow_from_larger_backing(self):
        self.setup('previous')
        self.q=torch.cat((self.q,self.q))[:6]
        with self.assertRaisesRegex(ValueError,'READ_STORAGE'):
            self.begin()

    def test_unrelated_fault_rejected(self):
        with self.assertRaisesRegex(ValueError,'NOT_PRODUCER'):
            ReaderStep(Projection('weight',2),{'a':layer()},current_stream=lambda:7)

    def test_declared_producer_is_not_changed_for_singleton_rows(self):
        self.setup('previous')
        self.spans=tuple(Span(str(i),i,i+1) for i in range(5))
        self.begin()
        for e in self.edges:
            self.read(e.path,qmm)
        self.assertNotIn('changed_reads',self.scope.finish()['events'])
