"""Real CPU ReaderStep plus a four-Worker replay of signed routing coordinates."""
from copy import deepcopy
from hashlib import sha256
import unittest

import torch

import test_ep_temporary as ep
from test_projection_events import Edge, Span, dq, layer, qmm
from test_v1_routed_packets import operands
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_catalogue import PATCH_PREVIOUS
from fault_injection.b3.service_dispatch_ops import checked_dispatch
from tools.service_validation.combined_previous import QsaStep, review_step
from fault_injection.b3.service_expert_binding import EP_PREVIOUS
from fault_injection.b3.service_projection_readers import ReaderStep
from fault_injection.b3.service_routed_inputs import RoutedInput
from fault_injection.b3.service_worker import RECIPES


NAME, = EP_PREVIOUS


class Previous(unittest.TestCase):
    def setUp(self):
        f = ep.FourWorkerJoin()
        f.setUp()
        self.group, self.placement, self.columns = f.owners.members, f.table, f.columns
        self.rows = {r:s['records'][0] for r,s in zip(self.group,f.reports,strict=True)}
        self.qsa = {}
        for r,row in self.rows.items():
            if not row['frame']['dummy']:
                row['frame'].update(counts=[2],requests=[sha256(b'biz').hexdigest()],slots=[31])
            # Destination slot 2 looks back to slot 3. The TopK column changed.
            e = f.owners.ep.index(r)
            row['ids'][-1] = [3,2,1,0]
            row.update(expanded=[v for v in (0,1,3,2) for _ in range(4)])
            self.consume_expert(row,e,[Span('biz',2,4)])
        self.refresh()

    def consume_expert(self, row, expert, spans):
        """Use the real dispatch adapter. Only the GMM kernels are CPU doubles."""
        site,proof,token,out = operands()
        m = site.module
        for field, value in vars(m).items():
            setattr(m,field,value[:1])
        ids = token.topk_ids = torch.tensor(row['ids'])
        token.hidden_states = torch.ones(len(ids),4,dtype=torch.bfloat16)
        inverse = out.combine_metadata.expanded_row_idx = torch.tensor(row['expanded'])
        counts = out.group_list = torch.tensor(row['sizes'])
        plan = checked_dispatch(ids,ids,inverse,counts,spans,experts=site.experts,local_start=expert)
        proof.update(spans=spans,plan=plan)
        q = out.hidden_states = torch.arange(64,dtype=torch.int8).reshape(16,4)
        s = out.dynamic_scale = torch.ones(16)
        packet = RoutedInput(RECIPES[NAME],site,proof,token,out,7,set(),
                             domain=(expert,expert+1,[None,None,(1,0),(1,1)]))
        down,factor = q.clone(),s.clone()
        expected = q.clone()
        if len(spans)==1:
            expected[2]=expected[3]
        def first(**kw):
            self.assertTrue(torch.equal(kw['x'],expected))
            self.assertEqual(kw['x'].data_ptr(),q.data_ptr())
            return down,factor
        def second(**kw):
            actual, = kw['x']
            self.assertTrue(torch.equal(actual,expected))
            self.assertEqual(actual.data_ptr()==down.data_ptr(),len(spans)==1)
            actual.zero_()  # Emulate a destructive terminal read of the whole packet.
            return [torch.zeros((16,4),dtype=torch.bfloat16)]
        before = q.clone()
        packet.apply(first,(),dict(x=q,x_scale=s,group_list=counts,group_list_type=1,
            dequant_mode=0,weight=[m.w13_weight],weight_scale=[m.w13_weight_scale],
            weight_assist_matrix=[m.w13_scale_bias]),True,lambda:7)
        packet.apply(second,(),dict(x=[down],weight=[m.w2_weight],bias=[m.w2_scale_bias],
            scale=[m.w2_weight_scale],per_token_scale=[factor],group_type=0,group_list=counts,
            group_list_type=1,split_item=2,output_dtype=torch.bfloat16),False,lambda:7)
        self.assertTrue(torch.equal(q,before) and torch.equal(down,before))
        row.update(order=fingerprint(plan.local_order),owners=fingerprint(packet.rows.owners),
                   slots=fingerprint(packet.rows.indices),previous=fingerprint(packet.batch.previous),
                   adjacent=len(packet.batch.previous),reads=packet.events)

    def refresh(self, split=False):
        for r,row in self.rows.items():
            row['frame_hash'] = fingerprint([self.rows[i]['frame'] for i in self.columns.column[r]])
            if not row['frame']['dummy']:
                self.qsa[r] = self.capture(row['frame'],rank=r,split=split)

    def capture(self, frame, *, rank, split=False, extra=False, short=False):
        modules = {'main':layer(),'idx':layer()}
        reader = ReaderStep(RECIPES[NAME],modules,current_stream=lambda:7)
        obs = QsaStep(NAME,reader,rank=rank,step=1,readers=[dict(qkv='main',index='idx')],axis=frame)
        spans = (Span('biz',0,2),) if len(frame['counts']) == 1 else (Span('a',0,1),Span('b',1,2))
        edges = [Edge('main',modules['main'],3),Edge('idx',modules['idx'],1 if short else 2)]
        for readers in ([[edges[0]],[edges[1]]] if split else [edges]):
            x = torch.tensor([[1.,-.3],[-.1,2.],[1.,1.]])[:readers[0].rows]
            q,s = dq(x)
            before, scales = q.clone(), s.clone()
            reader.produce(x,(q,s),spans,readers,7)
            obs.produced(readers[0].path)
            for edge in readers:
                reader.consume(edge.path,7,qmm,x1=q[:edge.rows],x2=edge.module.weight,
                               scale=edge.module.weight_scale,pertoken_scale=s[:edge.rows])
                self.assertTrue(torch.equal(q,before) and torch.equal(s,scales))
                if extra:
                    reader.outside(q,s)
        reader.finish()
        return obs

    def review(self,name=NAME):
        return review_step(name,qsa=self.qsa,records=self.rows,placement=self.placement,
                           group=self.group,step=1,k=4,columns=self.columns)

    def test_shared_and_local_readers_and_remote_to_idle(self):
        for split in (False,True):
            if split:
                self.refresh(split=True)
            result = self.review()
            self.assertFalse(result['qualification_granted'] or result['executable'])
            self.assertEqual(len(result['qsa']),2)
            for edge in result['qsa'].values():
                self.assertEqual(edge,dict(eligible=[(1,0)],shared=int(not split),changed=dict(main=1,idx=1)))
            for r in self.group:
                item, = result['experts'][r]['eligible']
                self.assertEqual(item['origin'],(1,1))
                self.assertEqual(item['slots'],(2,3))
                self.assertNotEqual(*item['choices'])
            self.assertIn('EXACT_CHANGED_SLOTS',result['missing'])

    def test_request_boundary_and_nonbusiness_padding(self):
        for row in self.rows.values():
            if not row['frame']['dummy']:
                row['frame'].update(counts=[1,1],requests=[sha256(c).hexdigest() for c in (b'a',b'b')],
                                    slots=[31,2])
        self.refresh()
        with self.assertRaisesRegex(ValueError,'PREVIOUS_INVERSE'):
            self.review()
        for r,row in self.rows.items():
            self.consume_expert(row,self.placement.members.index(r),[Span('a',2,3),Span('b',3,4)])
        report = self.review()
        self.assertFalse(any(v['eligible'] for v in report['experts'].values()))
        self.assertFalse(any(v['eligible'] for v in report['qsa'].values()))

    def test_readers_and_rollback(self):
        active = next(iter(self.qsa))
        frame = self.rows[active]['frame']
        with self.assertRaisesRegex(ValueError,'UNDECLARED_READER'):
            self.capture(frame,rank=active,extra=True)
        with self.assertRaisesRegex(ValueError,'PREVIOUS_PREFIX'):
            self.capture(frame,rank=active,short=True)
        source = self.rows
        for update in (dict(restored=0),dict(consumer_reads=2),dict(source_intact=False),
                       dict(private_code_bytes=64),dict(restored_packet_bytes=0)):
            self.rows = deepcopy(source)
            self.rows[active]['reads'][1].update(update)
            with self.subTest(update=update),self.assertRaises(ValueError):
                self.review()
        self.rows = source
        self.qsa[active].reader.events['restored_rows'] -= 1
        with self.assertRaisesRegex(ValueError,'PREVIOUS_QSA_RESTORE'):
            self.review()

    def test_same_requests_are_not_a_rank_or_step_witness(self):
        first,second = self.qsa
        self.qsa[first].step = 2
        with self.assertRaisesRegex(ValueError,'PREVIOUS_MISSING_QSA'):
            self.review()
        self.qsa[first].step = 1
        self.qsa[second].reader = self.qsa[first].reader
        with self.assertRaisesRegex(ValueError,'PREVIOUS_MISSING_QSA'):
            self.review()

    def test_no_visual_or_saturation_borrowing_and_no_missing_members(self):
        wrong = next(n for n,s in RECIPES.items() if s.mode=='saturation')
        for name in (PATCH_PREVIOUS,wrong):
            with self.assertRaisesRegex(ValueError,'PREVIOUS_CONTRACT'):
                self.review(name)
        self.rows.pop(self.group[0])
        with self.assertRaisesRegex(ValueError,'PREVIOUS_MEMBERS'):
            self.review()
