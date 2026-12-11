import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.b3.last_projection_protocol import validate_frame,check
from fault_injection.b3.unreviewed_path import UnreviewedPath


SITE='model.layers.39.mlp.down_proj'
TARGET='model.layers.39.self_attn.attn'


def fixture():
    r=NS(request_ids=['request'],modules={TARGET:object()})
    m=NS(actual_seq_lengths_q=[3],num_actual_tokens=3)
    return r,NS(attn_metadata={TARGET:m}),m


class Tests(unittest.TestCase):
    def test_actual_single_request_last_row(self):
        r,c,m=fixture();validate_frame(r,SITE,torch.ones(3,8),context=c)
    def test_padding_synthetic_request_or_foreign_metadata_rejected(self):
        for case in ('padding','synthetic','tokens','device_query','foreign','multi'):
            r,c,m=fixture()
            if case=='padding':m.actual_seq_lengths_q=[2]
            if case=='synthetic':m.actual_seq_lengths_q=[2,3]
            if case=='tokens':m.num_actual_tokens=4
            if case=='device_query':m.actual_seq_lengths_q=torch.tensor([3])
            if case=='foreign':c.attn_metadata={'other':m}
            if case=='multi':r.request_ids.append('other')
            with self.assertRaises(UnreviewedPath):validate_frame(r,SITE,torch.ones(3,8),context=c)
    def test_startup_config_scope(self):
        cfg=NS(model_config=NS(enforce_eager=True),parallel_config=NS(pipeline_parallel_size=1,prefill_context_parallel_size=1,decode_context_parallel_size=1,data_parallel_size=1),scheduler_config=NS(max_num_seqs=1),speculative_config=None)
        registry=NS(rules={'profile':'026'});runner=NS(vllm_config=cfg)
        with patch('fault_injection.b3.dense_mlp_protocol.check'):
            check(registry,object(),runner)
            for attr in ('pipeline_parallel_size','prefill_context_parallel_size','decode_context_parallel_size','data_parallel_size'):
                setattr(cfg.parallel_config,attr,2)
                with self.assertRaisesRegex(UnreviewedPath,'PARALLEL_ROW_JOIN'):check(registry,object(),runner)
                setattr(cfg.parallel_config,attr,1)

    def test_runtime_rejects_before_transform_and_old_path_is_unchanged(self):
        from fault_injection.b3.runtime import Runtime
        r=NS(indices={SITE:0},recipe={'handler':'inf_last','name':'named'},catalogue={'named':{'composition_gate':{'runtime_requirements':['glm_last_projection']}}},
             call_ordinals=[0],pending={},counts=torch.zeros(1,3,dtype=torch.int64),_trace_replacement=lambda site,old,new,oracle:new)
        value=torch.ones(3,8,dtype=torch.bfloat16)
        with patch('fault_injection.b3.last_projection_protocol.validate_frame',side_effect=UnreviewedPath('BAD_ROWS')),patch('fault_injection.b3.primitives.nonfinite_row') as transform:
            with self.assertRaisesRegex(UnreviewedPath,'BAD_ROWS'):Runtime._replace_impl(r,SITE,value)
            transform.assert_not_called();self.assertEqual(r.call_ordinals,[0]);self.assertFalse(r.pending)
            self.assertTrue(torch.equal(value,torch.ones_like(value)))
        r.catalogue={}
        with patch('fault_injection.b3.last_projection_protocol.validate_frame') as frame:
            out=Runtime._replace_impl(r,SITE,value);frame.assert_not_called()
            self.assertTrue(torch.isinf(out[-1]).all());self.assertTrue(torch.equal(out[:-1],value[:-1]))
