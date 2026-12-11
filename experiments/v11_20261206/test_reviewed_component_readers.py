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

    def test_packed_gdn_excludes_written_output_and_checks_signature(self):
        args={k:object() for k in ('mixed_qkvz','mixed_ba','core_attn_out','layer_name')}
        args['is_prefill']=True
        got=numeric_arguments('vllm::qwen_gdn_packed_attention_core_norm_with_output',args,reviewed=True)
        self.assertEqual(got,(args['mixed_qkvz'],args['mixed_ba']))
        self.assertNotIn(args['core_attn_out'],got)
        self.assertIsNone(numeric_arguments('vllm::qwen_gdn_packed_attention_core_norm_with_output',args,reviewed=False))
        args['unreviewed']=1
        self.assertIsNone(numeric_arguments('vllm::qwen_gdn_packed_attention_core_norm_with_output',args,reviewed=True))

    def test_topk_requires_reviewed_numeric_operation(self):
        args=dict(logits=object(),p=None,k=object())
        self.assertEqual(numeric_arguments('npu::npu_top_k_top_p',args,reviewed=True),tuple(args[k] for k in ('logits','k','p')))
        self.assertIsNone(numeric_arguments('npu::npu_top_k_top_p',args,reviewed=False))
        args['k']=None
        self.assertIsNone(numeric_arguments('npu::npu_top_k_top_p',args,reviewed=True))

    def test_opaque_gemm_counts_weight_only_after_success(self):
        from fault_injection.b3.runtime import Consumption
        values=[torch.ones(2) for _ in range(3)]
        ptrs=[t.untyped_storage().data_ptr() for t in values]
        fields=[SimpleNamespace(name=k) for k in ('x','weight','bias')]
        schema=SimpleNamespace(name='vllm::unquantized_gemm',arguments=fields,returns=[])
        class Op:
            _schema=schema
            def __init__(self,fail=False):self.fail=fail
            def __call__(self,*a,**kw):
                if self.fail:raise RuntimeError('GEMM failed')
                return None
        def runtime():
            return SimpleNamespace(mode='daily',measurement=False,pending={},
                counts=torch.zeros((3,3),dtype=torch.int64),weight_pointers={p:i for i,p in enumerate(ptrs)},kv_pointers={})
        with patch('fault_injection.b3.reviewed_component_readers.source_matches',return_value=True):
            r=runtime();Consumption(r).__torch_dispatch__(Op(),(),tuple(values),{})
            self.assertEqual(r.counts[:,1].tolist(),[0,1,0])
            r=runtime()
            with self.assertRaisesRegex(RuntimeError,'GEMM failed'):Consumption(r).__torch_dispatch__(Op(True),(),tuple(values),{})
            self.assertEqual(r.counts.sum().item(),0)
        with patch('fault_injection.b3.reviewed_component_readers.source_matches',return_value=False):
            r=runtime();Consumption(r).__torch_dispatch__(Op(),(),tuple(values),{})
            self.assertEqual(r.counts.sum().item(),0)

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

class SamplePhaseWeightTests(unittest.TestCase):
    def make(self, rank, legacy=False):
        import types
        from test_runner_adapters import PreparedRunner, make
        from test_logits_frame_join import SamplingRunner
        from test_runtime_candidate import Runner
        runner=Runner() if legacy=='no_sample' else SamplingRunner() if legacy else PreparedRunner()
        model=runner.model
        model.lm_head=torch.nn.Linear(8,16,bias=False,dtype=torch.bfloat16)
        model.lm_head.weight.requires_grad_(False)
        model.lm_head.quant_method=type('UnquantizedEmbeddingMethod',(),{})()
        model.lm_head.shard_indices=types.SimpleNamespace(org_vocab_start_index=16*rank,org_vocab_end_index=16*(rank+1))
        model.config=types.SimpleNamespace(vocab_size=16)
        class HeadModel(type(model)):
            def compute_logits(self,x):return torch.nn.functional.linear(x,self.lm_head.weight)
        model.__class__=HeadModel
        runtime=make(runner,rank=rank,size=2,exchange=lambda row:[dict(row,rank=i) for i in (0,1)],mode='daily')
        return runtime,types.SimpleNamespace(num_scheduled_tokens={'request':1})

    def test_new_runner_weight_read_in_sample_and_nonowner_guard(self):
        for rank in (0,1):
            r,step=self.make(rank)
            saved=r.model.lm_head.weight.detach().clone()
            r.runner.execute_model(step);baseline=r.runner.sample_tokens().clone()
            r.enable('b3.row12.vocabulary_collapse','owner',1);r.measurement=True
            r.runner.execute_model(step)
            self.assertEqual(r.status()['targets'][0]['consumed'],0)
            self.assertFalse(r.frame_evidence.page()['complete'])
            actual=r.runner.sample_tokens()
            self.assertEqual(r.status()['targets'][0]['consumed'],1)
            self.assertEqual(r.status()['targets'][0]['applied'],1 if rank==0 else 0)
            self.assertTrue(r.frame_evidence.page()['complete'])
            self.assertEqual(r.frame_evidence.page()['frames'][0]['target_count_delta'][0][1],1)
            if rank==0:self.assertTrue(torch.equal(actual[:,10:13],torch.zeros_like(actual[:,10:13])))
            else:self.assertTrue(torch.equal(actual,baseline))
            self.assertTrue(r.clean('owner',1)['restored'])
            self.assertTrue(torch.equal(saved,r.model.lm_head.weight))
            r.runner.execute_model(step);self.assertTrue(torch.equal(r.runner.sample_tokens(),baseline))

    def test_old_runner_execute_read_is_not_counted_twice(self):
        r,step=self.make(0,legacy=True)
        r.enable('b3.row12.vocabulary_collapse','owner',1);r.measurement=True
        r.runner.execute_model(step)
        self.assertEqual(r.status()['targets'][0]['consumed'],1)
        r.runner.sample_tokens()
        self.assertEqual(r.status()['targets'][0]['consumed'],1)
        self.assertTrue(r.frame_evidence.page()['complete'])
        self.assertTrue(r.clean('owner',1)['restored'])

    def test_runner_without_sample_finishes_execute_frame(self):
        r,step=self.make(0,legacy='no_sample')
        r.enable('b3.row12.vocabulary_collapse','owner',1);r.measurement=True
        r.runner.execute_model(step)
        self.assertEqual(r.status()['targets'][0]['consumed'],1)
        self.assertTrue(r.frame_evidence.page()['complete'])
        self.assertTrue(r.clean('owner',1)['restored'])

if __name__=='__main__':unittest.main()
