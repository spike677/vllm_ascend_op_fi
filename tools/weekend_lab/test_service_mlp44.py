"""Independent oracle for logical positions and real HC reader handoff."""
from types import SimpleNamespace as NS
import unittest

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_catalogue import CONTRACTS, MLP_NAME, MLP
from fault_injection.b3.service_expert_ops import mlp_rows
from fault_injection.b3.service_mlp import Q4MLP, V41MLP
from fault_injection.b3.service_worker import Binding

C = CONTRACTS[MLP_NAME]


class Rows(unittest.TestCase):
    def test_positions_not_storage_order(self):
        data = torch.arange(36,dtype=torch.bfloat16).view(9,4)
        data[3:5].fill_(float('nan'))
        before = data.view(torch.uint8).clone()
        spans = [Span('a',0,3),Span('b',5,8)]
        pos = torch.tensor([3,4,5,-1,-1,600,601,602,-1]).expand(3,9)
        out, metrics = mlp_rows(data,pos,spans,C,sample=True)
        expected = data.clone()
        expected[[1,5,7]] = 0
        self.assertTrue(torch.equal(out.view(torch.uint8),expected.view(torch.uint8)))
        self.assertTrue(torch.equal(before,data.view(torch.uint8)))
        self.assertEqual((metrics['changed_rows'],metrics['kept_rows']), (3,3))
        self.assertEqual([m['selected'] for m in metrics['segments']], [1,2])

    def test_absent_invalid_and_unchanged(self):
        x = torch.ones((2,4),dtype=torch.bfloat16)
        for pos in ([0,2], [-1,0], [[0,1],[0,1],[2,3]], [1.0,2.0]):
            with self.assertRaises(ValueError):
                mlp_rows(x,torch.tensor(pos),[Span('a',0,2)],C)
        y,m = mlp_rows(x,torch.tensor([1,3]),[Span('a',0,1),Span('b',1,2)],C)
        self.assertIs(x,y)
        self.assertEqual(m['changed'],0)


class Producer:
    is_sequence_parallel = False
    gate = NS(weight=torch.ones(3,4))
    def forward(self,x):
        return x


class Layer:
    hc_count = 2
    hyper_hidden_size = 8
    hc_mult = 4
    layer_idx = 0
    use_sequence_parallel = use_hc_sequence_parallel = False
    def __init__(self):
        self.mlp = Producer()

    def forward(self,x,positions=None):
        return self.mlp.forward(x)

    def hc_post(self,values,residual,*args):
        self.calls += 1
        return values.unsqueeze(1)+residual

    def combine(self,residual,values,gate):
        self.calls += 1
        return values.repeat(1,self.hc_count)+residual

    def combine_and_mix(self,residual,values,gate):
        return self.combine(residual,values,gate),values,gate


class Runner:
    def __init__(self,q4):
        self.layer = Layer()
        self.layer.layer_idx = 3 if q4 else 0
        self.next = NS(attn_hyper_connection=Layer(),layer_idx=4,use_hc_sequence_parallel=False)
        self.model = self
        self.vllm_config = NS(model_config=NS(hf_text_config=NS(hidden_size=4)))
        self.rows = torch.ones((3,4),dtype=torch.bfloat16)
        self.q4 = q4

    def named_modules(self,**kw):
        return [('layers.0',self.layer)]

    def get_submodule(self,name):
        return self.next if name.endswith('.4') else self.layer

    def prepare_inputs(self):
        pass
    _prepare_inputs = prepare_inputs

    def execute_model(self,live,*,wrong=False,missing=False,bad_channels=False):
        live.steps += 1
        live.frame = (dict(request_ids=['a','b'],status='OBSERVED',token_row_status='OBSERVED',
                           token_row_ranges={'a':[0,2],'b':[2,3]}),{'a':2,'b':1})
        res = torch.ones((3,8) if self.q4 else (3,4,4),dtype=self.rows.dtype)
        if not self.q4:
            self.layer.hc_post(self.rows,res,None,None)
        if bad_channels:
            if self.q4:
                self.next.attn_hyper_connection.hyper_hidden_size = 4
            else:
                self.layer.hc_mult = 3
        x = self.layer.forward(x=self.rows,positions=torch.tensor([1,2,4]))
        if missing:
            return x
        if wrong:
            x = x.clone()
        if self.q4:
            return self.next.attn_hyper_connection.combine_and_mix(res,x,None)[0]
        return self.layer.hc_post(x,res,None,None)


class PinTest(unittest.TestCase):
    def exercise(self,q4,**kw):
        runner = Runner(q4)
        binding = Binding(runner,runner.layer.mlp,Q4MLP if q4 else V41MLP,None,measure=True,role=MLP)
        stamp = dict(service='a',owner='b',generation=1,action='enable')
        binding.step('drained',stamp,MLP_NAME)
        binding.step('applied',stamp,MLP_NAME)
        live = binding.live
        reader = live.reader
        reader.calls = 0
        for _ in range(2):
            result = runner.execute_model(live,**kw)
        summary = binding.snapshot()
        self.assertEqual(reader.calls,(0 if q4 else 2) + (0 if kw.get('missing') else 2))
        self.assertEqual(summary['role'],MLP.key)
        self.assertEqual(summary['reader'],'attn_hyper_connection' if q4 else 'npu_hc_post')
        self.assertIsNone(live.pending)
        self.assertEqual(live.path.positions,None)
        self.assertEqual(summary['attempts']['failed' if kw else 'hits'],2)
        self.assertTrue(torch.equal(runner.rows,torch.ones_like(runner.rows)))
        if not kw:
            self.assertEqual(result.reshape(3,-1)[:,0].tolist(),[2,1,1])
            m = next(iter(summary['examples'].values()))['detail']['metrics']
            self.assertEqual(m['output_shape'],[3,8] if q4 else [3,4,4])
            self.assertEqual(m['residual_shape'],m['output_shape'])
            self.assertEqual(m['segments'][0]['kept_nonzero'],1)
            self.assertEqual(summary['readers'],4)
        elif kw.get('wrong') or kw.get('bad_channels'):
            self.assertTrue((result==2).all())
        stamp['action'] = 'disable'
        binding.step('drained',stamp,MLP_NAME)
        binding.step('applied',stamp,MLP_NAME)
        self.assertTrue(binding.audit()['idle_audit'])
        self.assertNotIn('forward',vars(runner.layer.mlp))
        self.assertNotIn('combine',vars(reader))
        self.assertNotIn('hc_post',vars(reader))

    def test_both_readers(self):
        for q in (True,False):
            for args in ({},{'wrong':True},{'missing':True},{'bad_channels':True}):
                with self.subTest(q=q,args=args):
                    self.exercise(q,**args)
