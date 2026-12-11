import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.b3 import mla_component_reader as reader, mla_state_reset as resetter
from fault_injection.b3 import state_reset_dispatch as dispatch
from test_request_state_reset import runtime

def fixture():
    r=runtime();modules={}
    types=[('vllm_ascend.ops.mla','AscendMultiHeadLatentAttention'),
           ('vllm_ascend.attention.mla_v1','AscendMLAImpl'),
           ('vllm_ascend.attention.mla_v1','AscendMLAMetadata'),
           ('vllm_ascend.core.kv_cache_interface','AscendMLAAttentionSpec'),
           ('vllm.model_executor.layers.attention.mla_attention','MLAAttention')]
    for mod,name in types:
        modules.setdefault(mod,NS());setattr(modules[mod],name,type(name,(),{'__module__':mod}))
    def new(name):return next(getattr(m,name)() for m in modules.values() if hasattr(m,name))
    owner=new('MLAAttention');owner.impl=new('AscendMLAImpl')
    owner.impl.fa_quant_layer=False;owner.impl.enable_mlapo=False;owner.use_sparse=False
    owner.kv_lora_rank=8;owner.qk_rope_head_dim=4;owner.head_size=12;owner.layer_name='mla.attn'
    owner.kv_cache=(torch.ones(2,4,1,8,dtype=torch.bfloat16),torch.ones(2,4,1,4,dtype=torch.bfloat16))
    spec=new('AscendMLAAttentionSpec');spec.scale_dim=0;spec.cache_sparse_sfa_c8=False
    spec.store_on_host=False;spec.compress_ratio=1;spec.num_kv_heads=1
    spec.head_size=12;spec.block_size=4;spec.dtype=torch.bfloat16
    wrapper=new('AscendMultiHeadLatentAttention');wrapper.mla_attn=owner;wrapper.hidden_size=16
    r.runner.compilation_config.static_forward_context={'mla':wrapper,'mla.attn':owner}
    r.runner.kv_caches=[owner.kv_cache]
    r.runner.kv_cache_config.kv_cache_groups=[NS(layer_names=['mla.attn'],kv_cache_spec=spec)]
    r.runner.vllm_config.parallel_config=NS(prefill_context_parallel_size=1,decode_context_parallel_size=1)
    meta=new('AscendMLAMetadata');meta.num_actual_tokens=2
    args=dict(hidden_states=torch.ones(2,16),output=torch.empty(2,16),need_gather_q_kv=False,layer_name='mla')
    return r,modules,owner,spec,args,{'mla.attn':meta}

def payload():return dict(phase='prepare',prefix_reset_confirmed=True,boot_ids={str(r):'boot'+str(r) for r in (2,4,6,8)})

class MLAReaderResetTests(unittest.TestCase):
    def test_only_hidden_operand_is_a_reader(self):
        r,mods,o,s,args,metadata=fixture()
        with patch.dict(sys.modules,mods),patch.object(reader,'source_proof',return_value={}):
            result=reader.numeric_arguments(r,args,metadata)
        self.assertEqual(len(result),1);self.assertIs(result[0],args['hidden_states'])

    def test_dummy_unknown_branch_source_or_output_alias_never_count(self):
        for case in ('dummy','empty','cp','sparse','mlapo','quant','foreign','alias','arg','source'):
            with self.subTest(case=case):
                r,mods,o,s,args,metadata=fixture()
                if case=='dummy':metadata=None
                if case=='empty':metadata['mla.attn'].num_actual_tokens=0
                if case=='cp':r.runner.vllm_config.parallel_config.decode_context_parallel_size=2
                if case=='sparse':o.use_sparse=True
                if case=='mlapo':o.impl.enable_mlapo=True
                if case=='quant':o.impl.fa_quant_layer=True
                if case=='foreign':o.impl=NS(fa_quant_layer=False,enable_mlapo=False)
                if case=='alias':args['output']=args['hidden_states']
                if case=='arg':args['extra']=1
                side=ValueError('source changed') if case=='source' else None
                with patch.dict(sys.modules,mods),patch.object(reader,'source_proof',return_value={},side_effect=side):
                    self.assertIsNone(reader.numeric_arguments(r,args,metadata))

    def test_prepare_readonly_then_both_cache_parts_zeroed(self):
        with torch.inference_mode():r,mods,o,s,args,metadata=fixture()
        p=payload();before=r.model.weight.clone()
        with patch.dict(sys.modules,mods),patch.object(resetter,'verify_sources',return_value={}):
            prep=dispatch.reset(r,p)
            self.assertTrue(all(t.count_nonzero()>0 for t in o.kv_cache))
            p.update(phase='commit',tokens={str(i):prep['token'] for i in r.group.members})
            done=dispatch.reset(r,p)
        self.assertTrue(done['evidence']['all_views_zero_verified'])
        self.assertEqual(done['evidence']['views'],2)
        self.assertFalse(done['evidence']['old_snapshot_written'])
        self.assertTrue(torch.equal(before,r.model.weight))
        self.assertTrue(all(t.count_nonzero()==0 for t in o.kv_cache))

    def test_bad_layout_owner_spec_pool_or_features_reject_before_write(self):
        for case in ('spec','owner','cp','fp8','shape','width','scale','sparse','offload','compress','pool','parameter','active','draft'):
            with self.subTest(case=case):
                r,mods,o,s,args,metadata=fixture()
                if case=='spec':s.__class__=type(type(s).__name__,(),{'__module__':type(s).__module__})
                if case=='owner':o.impl=NS()
                if case=='cp':r.runner.vllm_config.parallel_config.prefill_context_parallel_size=2
                if case=='fp8':s.dtype=torch.uint8
                if case=='shape':o.kv_cache=(o.kv_cache[0].transpose(1,2),o.kv_cache[1])
                if case=='width':s.head_size=13
                if case=='scale':s.scale_dim=1
                if case=='sparse':s.cache_sparse_sfa_c8=True
                if case=='offload':s.store_on_host=True
                if case=='compress':s.compress_ratio=4
                if case=='pool':r.runner.kv_caches.append(torch.ones(2))
                if case=='parameter':r.model=torch.nn.Module();r.model.register_parameter('x',torch.nn.Parameter(o.kv_cache[0]))
                if case=='active':r.owner='active'
                if case=='draft':r.runner.vllm_config.speculative_config=NS()
                with patch.dict(sys.modules,mods),self.assertRaises(ValueError):resetter.prepare(r)
                self.assertTrue(all(t.count_nonzero()>0 for t in o.kv_cache))

    def test_missing_rank_changed_view_and_boot_reject_commit(self):
        for case in ('rank','view','boot'):
            r,mods,o,s,args,metadata=fixture();p=payload()
            with patch.dict(sys.modules,mods),patch.object(resetter,'verify_sources',return_value={}):
                prep=resetter.reset(r,p);p.update(phase='commit',tokens={str(i):prep['token'] for i in r.group.members})
                if case=='rank':del p['tokens']['4']
                if case=='view':o.kv_cache=(o.kv_cache[0].clone(),o.kv_cache[1]);r.runner.kv_caches=[o.kv_cache]
                if case=='boot':r.boot_id='changed'
                with self.assertRaises(ValueError):resetter.reset(r,p)
            self.assertTrue(all(t.count_nonzero()>0 for t in o.kv_cache))

    def test_old_reader_dispatch_is_unchanged(self):
        r=NS();schema=NS(name='aten::mm');args=(object(),)
        with patch('fault_injection.b3.reviewed_component_readers.select',return_value=args) as old:
            self.assertIs(reader.select(r,schema,args,{}),args)
            old.assert_called_once_with(r,schema,args,{})

if __name__=='__main__':unittest.main()
