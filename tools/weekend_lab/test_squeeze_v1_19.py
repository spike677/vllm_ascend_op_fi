"""V1 schedule, replicated projection selector and D032 consumer CPU fixtures."""
from types import SimpleNamespace as Obj
import unittest

import numpy as np
import torch

from fault_injection.b3.quant_squeeze import Squeeze
from fault_injection.b3.quant_squeeze_v1 import SqueezeV1, index_projection


class AscendW8A8DynamicLinearMethod:
    act_quant_type = torch.int8


class DeepseekV41Indexer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads, self.width = 32, 128
        m = self.wq_b = torch.nn.Module()
        m.weight = torch.nn.Parameter(torch.zeros(1280, 4096, dtype=torch.int8), requires_grad=False)
        m.weight_scale = torch.nn.Parameter(torch.ones(4096, dtype=torch.bfloat16), requires_grad=False)
        m.quant_method = Obj(quant_method=AscendW8A8DynamicLinearMethod())


class Select(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(4)])
        for i in (1,3):
            layer = self.model.layers[i]
            layer.self_attn = torch.nn.Module()
            layer.self_attn.indexer = DeepseekV41Indexer()
        self.cfg = Obj(index_source_layer_ids=[1,3], kv_source_layer_ids=[1,3],
                       compress_ratios=[0,2,0,2], num_hidden_layers=4,
                       q_lora_rank=1280, index_n_heads=32, index_head_dim=128)

    def select(self, fmt=29):
        return index_projection(self.model, self.cfg, lambda w: fmt)

    def test_original_layer_numbers(self):
        self.assertEqual(self.select()[0], 'layers.1.self_attn.indexer.wq_b')
        self.cfg.index_source_layer_ids = [3]
        self.assertEqual(self.select()[0], 'layers.3.self_attn.indexer.wq_b')
        self.cfg.compress_ratios[3] = 0
        with self.assertRaisesRegex(ValueError,'INDEX_RATIO'):
            self.select()

    def test_no_substitution(self):
        self.cfg.index_source_layer_ids = [3,1]
        with self.assertRaisesRegex(ValueError,'INDEX_SOURCES'):
            self.select()
        self.cfg.index_source_layer_ids = [1,3]
        with self.assertRaisesRegex(ValueError,'INDEX_LAYOUT'):
            self.select(2)
        self.model.alias = self.select()[1].weight_scale
        with self.assertRaisesRegex(ValueError,'INDEX_ALIAS'):
            self.select()


class Runner:
    def __init__(self):
        self.use_dcp, self.dcp_size = False, 1
        self.vllm_config = Obj(model_config=Obj(enforce_eager=True),
            parallel_config=Obj(prefill_context_parallel_size=1, pipeline_parallel_size=1,
                                data_parallel_size=1, enable_dbo=False),
            speculative_config=None, lora_config=None, kv_transfer_config=None)
        self.ops = Obj(npu_dynamic_quant=self.dq, npu_quant_matmul=self.qmm)
        self.layer = Obj(forward=self.forward, weight=torch.eye(4,dtype=torch.int8),
                         weight_scale=torch.ones(4,dtype=torch.bfloat16))
        self.calls = 0
        self.issue = None

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        n = scheduler_output.total_num_scheduled_tokens
        self.num_scheduled_tokens = Obj(np=num_scheduled_tokens)
        self.query_start_loc = Obj(np=np.cumsum([0,*num_scheduled_tokens]))
        self.req_indices = Obj(np=np.repeat(np.arange(len(num_scheduled_tokens)),num_scheduled_tokens))
        if self.issue=='bad_index':
            self.req_indices.np[0]=1
        return None,None,n

    def dq(self,x,dst_type):
        s = x.abs().amax(1)/127
        return torch.round(x/s[:,None]).to(dst_type),s

    def qmm(self,x1,x2,scale,*,pertoken_scale,output_dtype,bias):
        self.calls += 1
        if self.issue=='consumer':
            raise RuntimeError('QMM_FAULT')
        return (x1.float()*pertoken_scale[:,None]).to(output_dtype)

    def forward(self,x):
        operand=x.clone() if self.issue=='substitution' else x
        q,s=self.ops.npu_dynamic_quant(operand,dst_type=torch.int8)
        return self.ops.npu_quant_matmul(q,self.layer.weight,self.layer.weight_scale,
                                        pertoken_scale=s,bias=None,output_dtype=x.dtype)

    def execute_model(self,scheduler_output):
        ids=tuple(reversed(scheduler_output.num_scheduled_tokens))
        self.input_batch=Obj(req_ids=ids,num_reqs=len(ids),req_id_to_index={k:i for i,k in enumerate(ids)})
        counts=np.array([scheduler_output.num_scheduled_tokens[k] for k in ids], dtype=np.int32)
        self._prepare_inputs(scheduler_output,counts)
        n=scheduler_output.total_num_scheduled_tokens+int(self.issue=='padded')
        x=torch.tensor([[2.,4.,8.,-10.]]).repeat(n,1)
        x[-1,3]=-500.
        return self.layer.forward(x)


class Active(unittest.TestCase):
    def setUp(self):
        self.r=Runner()
        self.h=SqueezeV1(self.r,self.r.layer,self.r.ops,Squeeze('shared_int8'),measure=True)
        self.batch=Obj(num_scheduled_tokens={'a':1,'b':3},total_num_scheduled_tokens=4,
                       scheduled_spec_decode_tokens={})

    def test_reuse(self):
        base=self.r.execute_model(self.batch)
        self.h.attach()
        for _ in range(3):
            self.assertFalse(torch.equal(self.r.execute_model(self.batch),base))
        self.h.detach()
        self.assertTrue(torch.equal(self.r.execute_model(self.batch),base))
        r=self.h.report()
        self.assertTrue(r['idle'])
        self.assertEqual(r['attempts']['hits'],3)
        self.assertEqual([i['tokens'] for i in r['examples']['2-multi']['detail']['metrics']['per_request']],[3,1])
        self.assertEqual(self.r.calls,5)

    def test_unproven_unchanged_no_replay(self):
        for issue in ('padded','bad_index','substitution'):
            with self.subTest(issue=issue):
                r=Runner()
                r.issue=issue
                base=r.execute_model(self.batch)
                live=SqueezeV1(r,r.layer,r.ops,Squeeze('requant_scale',64))
                live.attach()
                self.assertTrue(torch.equal(r.execute_model(self.batch),base))
                live.detach()
                self.assertEqual(r.calls,2)
                self.assertIsNotNone(live.report()['first_failure'])
                self.assertEqual(live.report()['attempts']['hits'],0)
                self.assertEqual(live.report()['rejected'],1)

    def test_consumer_exception_once(self):
        self.r.issue='consumer'
        self.h.attach()
        with self.assertRaisesRegex(RuntimeError,'QMM_FAULT'):
            self.r.execute_model(self.batch)
        self.h.detach()
        self.assertEqual(self.r.calls,1)
        self.assertIsNone(self.h.source)
        self.assertEqual(self.h.report()['attempts']['failed'],1)

    def test_unknown_path_and_partial_install(self):
        cfg=self.r.vllm_config.parallel_config
        cfg.enable_dbo=True
        with self.assertRaisesRegex(ValueError,'UNREVIEWED'):
            self.h.attach()
        cfg.enable_dbo=False
        del self.r.ops.npu_quant_matmul
        with self.assertRaises(AttributeError):
            self.h.attach()
        self.assertTrue(self.h.report()['idle'])
        self.assertNotIn('_prepare_inputs',vars(self.r))
        self.assertIs(self.r.layer.forward.__self__,self.r)


if __name__=='__main__':unittest.main()
