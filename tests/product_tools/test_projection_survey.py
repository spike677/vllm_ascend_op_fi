import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

import torch

from fault_injection.b3.service_projection_survey import ProjectionSurvey


class Linear:
    def apply(self, layer, x, bias=None):
        return torch.nn.functional.linear(x, layer.weight, bias)


class Processor:
    def _get_logits_normal(self, hidden_states, lm_head, embedding_bias=None):
        return self._gather_logits(lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias))

    def _gather_logits(self, logits):
        self.calls += 1
        return logits.clone()


class Runner:
    def __init__(self):
        self.weight = torch.randn(6, 8, dtype=torch.bfloat16)
        self.layer = Obj(quant_method=Linear(), weight=self.weight, reduce_results=True)
        self.processor = Processor()
        self.processor.calls = 0
        self.model = Obj(get_submodule=lambda k: self.layer if k.endswith('lm_head') else self.processor)

    def sample(self, hidden_states, input_batch):
        return self.processor._get_logits_normal(hidden_states, self.layer)


class Grouped:
    def _wo_a_bmm(self, o_proj_input):
        return torch.bmm(o_proj_input.transpose(0,1), self.wo_a.weight).transpose(0,1).contiguous()


class DSA:
    def _project_output(self, attn, output, hidden_states, metadata, *, projected):
        grouped = attn.dsa_attn.dsa_attn.impl._wo_a_bmm(output)
        projected[:] = attn.wo_b.quant_method.apply(attn.wo_b, grouped.flatten(1))
        return projected


class Decoder:
    layer_idx=0
    def hc_post(self, x, residual, post, comb):
        return x + residual


class SurveyTests(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.r=Runner()
        self.batch=Obj(num_reqs=2,req_ids=['a','b'],logits_indices=torch.tensor([0,3]),
                       num_draft_tokens=0,query_start_loc_np=[0,1,4],positions=torch.tensor([0,0,1,2]),
                       num_computed_prefill_tokens_np=[0,0],prefill_len_np=[1,12],
                       num_scheduled_tokens=[1,3])
        self.x=torch.randn(2,8,dtype=torch.bfloat16)
        self.identity=dict(rank=0,tp=[0,1],boot='test')

    def observe(self, q4=True, fmt=2):
        tap=ProjectionSurvey(self.r,self.identity,self.root,lambda t:fmt,q4=q4)
        self.addCleanup(tap.detach)
        return tap

    def test_q4_no_repeat_no_write(self):
        original=self.r.weight.clone()
        expected=self.r.sample(self.x,self.batch)
        tap=self.observe()
        self.assertTrue(torch.equal(expected,self.r.sample(self.x,self.batch)))
        self.assertEqual(self.r.processor.calls,2)
        self.assertTrue(torch.equal(original,self.r.weight))
        row=json.loads(tap.file.read_text())
        self.assertEqual(row['gathers'],[True])
        self.assertEqual(row['valid'],[0])
        self.assertEqual(row['applications'][0]['dispatch'],'aten.mm.default')
        self.assertFalse(row['qualified'])
        self.assertFalse(tap.status()['pending'])

    def test_read_only_worker_cannot_arm(self):
        import sys
        import os
        from unittest.mock import patch
        from fault_injection.b3 import service_worker as worker
        group=Obj(ranks=[0,1],rank_in_group=0)
        modules={'torch_npu':Obj(), 'vllm.distributed.parallel_state':Obj(get_tp_group=lambda:group)}
        ext=worker.ServiceExtension()
        ext.rank=0
        ext.model_runner=self.r
        self.r.vllm_config=Obj(parallel_config=Obj(tensor_parallel_size=2,enable_expert_parallel=False))
        ext._dcat_binding=None
        ext._dcat_service_identity=dict(self.identity,survey_only=True,ep=None)
        ext._dcat_tap=self.observe()
        payload=dict(stamp={'action':'enable'},boots={'0':'test'})
        with patch.dict(sys.modules,modules), patch.dict(os.environ,DCAT_SERVICE_PROFILE='q4-tp2',
                VLLM_SERVER_DEV_MODE=''), patch.object(worker,'candidate') as choose:
            self.assertTrue(ext.dcat_service('status',payload)['ok'])
            for stage in ('drained','applied'):
                result=ext.dcat_service(stage,payload)
                self.assertFalse(result['ok'])
                self.assertIn('PROJECTION_SURVEY_READ_ONLY',result['error'])
            choose.assert_not_called()
            self.assertIsNone(ext._dcat_binding)

    def test_foreign_format_is_only_observed(self):
        tap=self.observe(fmt=29)
        self.r.sample(self.x,self.batch)
        self.assertEqual(json.loads(tap.file.read_text())['applications'][0]['reason'],'RANGE_ND')
        self.assertEqual(self.r.processor.calls,1)

    def test_rollback_on_partial_attach(self):
        del self.r.processor.calls
        self.r.processor._gather_logits=None
        with self.assertRaisesRegex(ValueError,'D032_BUSY'):
            self.observe()
        self.assertNotIn('sample',vars(self.r))
        self.assertNotIn('_get_logits_normal',vars(self.r.processor))

    def test_v41_only_first_consumer(self):
        layer=Decoder()
        impl=Grouped()
        impl.wo_a=Obj(weight=torch.randn(2,6,4,dtype=torch.bfloat16))
        impl.wo_b=self.r.layer
        attn=layer.self_attn=Obj(wo_a=impl.wo_a,wo_b=impl.wo_b,v41_impl=DSA(),
                                dsa_attn=Obj(dsa_attn=Obj(impl=impl)))
        self.r.model=Obj(named_modules=lambda **kw:[('layers.0',layer)],get_submodule=lambda name:layer)
        tap=self.observe(q4=False)
        x=torch.randn(3,2,6,dtype=torch.bfloat16)
        projected=torch.empty(3,6,dtype=torch.bfloat16)
        y=attn.v41_impl._project_output(attn,x,x,Obj(swa=Obj(num_actual_tokens=2)),projected=projected)
        self.assertTrue(tap.status()['pending'])
        layer.hc_post(y,y,None,None)
        layer.hc_post(y,y,None,None)
        row=json.loads(tap.file.read_text())
        self.assertEqual(row['actual'],2)
        self.assertEqual(row['hidden_rows'],3)
        self.assertTrue(row['post_input'])
        self.assertEqual(row['applications'][0]['dispatch'],'aten.mm.default')
        self.assertTrue(any(v['projected_destination'] for v in row['edges']))
        self.assertFalse(tap.status()['pending'])
        self.assertIsNone(tap.boundary)
