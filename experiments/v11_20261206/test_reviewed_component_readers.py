import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from fault_injection.b3.reviewed_component_readers import numeric_arguments

class ComponentReaderTests(unittest.TestCase):
    def test_gdn_does_not_consume_output_buffers_or_aiter_variant(self):
        args=dict(qkv_or_qkvz=object(),b_or_ba=object(),a_or_z_out=object(),core_attn_out=object(),layer_name='layer',use_aiter=False)
        got=numeric_arguments('vllm::qwen_gdn_attention_core',args,reviewed=True)
        self.assertEqual(got,tuple(args[k] for k in ('qkv_or_qkvz','b_or_ba','a_or_z_out')))
        self.assertNotIn(args['core_attn_out'],got)
        self.assertIsNone(numeric_arguments('vllm::qwen_gdn_attention_core',args,reviewed=False))
        args['use_aiter']=True
        self.assertIsNone(numeric_arguments('vllm::qwen_gdn_attention_core',args,reviewed=True))

    def test_qkv_versions_and_shape_only(self):
        args={k:object() for k in ('qkv','q_weight','k_weight','cos_sin','num_q_heads','num_kv_heads','head_size','eps','mrope_section','is_interleaved','rope_dim','q_bias','k_bias','has_gate')}
        self.assertIn(args['qkv'],numeric_arguments('vllm::triton_split_qkv_rmsnorm_mrope',args,reviewed=True))
        args.update(positions=object(),weight_offset=0.)
        self.assertIn(args['positions'],numeric_arguments('vllm::triton_split_qkv_rmsnorm_mrope',args,reviewed=True))
        args['unknown']=1
        self.assertIsNone(numeric_arguments('vllm::triton_split_qkv_rmsnorm_mrope',args,reviewed=True))
        self.assertEqual(numeric_arguments('vllm::maybe_chunk_residual',{},reviewed=True),())

class DispatchReaderTests(unittest.TestCase):
    def test_success_only_consumes_inputs_once_and_never_output(self):
        from fault_injection.b3.runtime import Consumption
        tensors=[torch.ones(2) for _ in range(4)]
        pointers=[t.untyped_storage().data_ptr() for t in tensors]
        def runtime():
            return SimpleNamespace(mode='daily',contract_store=None,measurement=False,
                pending={p:(i,t) for i,(p,t) in enumerate(zip(pointers,tensors))},
                counts=torch.zeros((4,3),dtype=torch.int64),weight_pointers={},kv_pointers={},targets=list('abcd'))
        schema=SimpleNamespace(name='vllm::qwen_gdn_attention_core',returns=[])
        class Op:
            _schema=schema
            def __init__(self,fail=False):self.fail=fail;self.calls=0
            def __call__(self,*args,**kwargs):
                self.calls+=1
                if self.fail:raise RuntimeError('kernel failed')
        with patch('fault_injection.b3.reviewed_component_readers.select',return_value=tuple(tensors[:3])):
            r=runtime();op=Op()
            Consumption(r).__torch_dispatch__(op,(),tuple(tensors),{})
            self.assertEqual(op.calls,1);self.assertEqual(r.counts[:,1].tolist(),[1,1,1,0])
            self.assertEqual(set(r.pending),{pointers[3]})
            r=runtime();op=Op(True)
            with self.assertRaisesRegex(RuntimeError,'kernel failed'):
                Consumption(r).__torch_dispatch__(op,(),tuple(tensors),{})
            self.assertEqual(op.calls,1);self.assertEqual(r.counts.sum().item(),0)
            self.assertEqual(len(r.pending),4)

if __name__=='__main__':unittest.main()
