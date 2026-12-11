import copy
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.b3 import qwen_qsa_protocol as protocol


def fixture():
    def fn(self,*args,**kwargs):return None
    def make(module,name,methods):return type(name,(),dict(__module__=module,**{m:fn for m in methods}))()
    def projection(kind):
        p=make('vllm_ascend.ops.linear','Ascend'+kind+('Linear' if kind=='Replicated' else 'ParallelLinear'),['forward'])
        scheme=make('vllm_ascend.quantization.methods.w8a8.w8a8_dynamic','AscendW8A8DynamicLinearMethod',['apply','prepare_input_for_overlap']);scheme.act_quant_type=torch.int8
        outer=make('quant','Outer',['apply']);outer.quant_method=scheme;p.quant_method=outer
        p.weight=torch.ones((4,8),dtype=torch.int8);p.weight_scale=torch.ones(8,dtype=torch.bfloat16);p.tp_size=4;p.tp_rank=2;p.gather_output=False;p.custom_op=None;p._chunk_size=0
        return p
    a=make('vllm_ascend.models.qwen4_exp.qsa','AscendQwen4ExpQSAAttention',['forward','_run_qsa']);a.fuse_indexer_projection=False;a.attn_output_gate=True
    a.qkv_proj=projection('QKV');a.indexer=make('vllm_ascend.models.qwen4_exp.qsa','AscendQSAIndexer',['forward','project_qk']);a.indexer.index_qk_proj=projection('Replicated')
    d=NS(config=NS(model_type='qwen4_exp_text',hidden_size=4,num_hidden_layers=1,layer_types=['qwen_sparse_attention']),layers=[NS(layer_type='qwen_sparse_attention',self_attn=a)],start_layer=0,end_layer=1,use_sequence_parallel=False)
    r=NS(vllm_config=NS(model_config=NS(enforce_eager=True,dtype=torch.bfloat16),parallel_config=NS(pipeline_parallel_size=1,data_parallel_size=1,prefill_context_parallel_size=1,decode_context_parallel_size=1),speculative_config=None,lora_config=None))
    model=NS(language_model=NS(model=d));model.named_modules=lambda:[('',model),('layer.self_attn',a)]
    reg=NS(rules={'profile':'qwen4'},source=lambda obj:{},model=model,runner=r)
    plans=[dict(parent='layer.self_attn',producer='main',consumers={'main':'full','side':'prefix'})]
    return reg,d,r,NS(world_size=4,rank_in_group=2),plans,a


class Tests(unittest.TestCase):
    def test_actual_tp4_simulation_has_complete_pair(self):
        reg,d,r,tp,plans,a=fixture()
        with patch('fault_injection.b3.shared_prepared_runtime.groups',return_value=plans):
            self.assertEqual(protocol.check(reg,d,r,tp_group=tp),[a.qkv_proj,a.indexer.index_qk_proj])

    def test_live_normalized_labels_are_used_instead_of_serialized_label(self):
        for label in ('qwen_sparse_attention','indexed_attention'):
            reg,d,r,tp,plans,a=fixture()
            d.config.layer_types=[label];d.layers[0].layer_type=label
            with patch('fault_injection.b3.shared_prepared_runtime.groups',return_value=plans):
                self.assertEqual(protocol.check(reg,d,r,tp_group=tp),[a.qkv_proj,a.indexer.index_qk_proj])
        for label in ('full_attention','unknown_attention'):
            reg,d,r,tp,plans,a=fixture()
            d.config.layer_types=[label];d.layers[0].layer_type=label
            with patch('fault_injection.b3.shared_prepared_runtime.groups',return_value=plans),self.assertRaisesRegex(ValueError,'LAYER_KIND_UNREVIEWED'):
                protocol.check(reg,d,r,tp_group=tp)

    def test_wrong_branch_partial_pair_or_shared_storage_refused(self):
        for case in ('image','eager','pcp','lora','mtp','model','raw_config','layers','sp','plans','fused','gate','indexer','class','tp','rank','gather','chunk','scheme','shared_scheme','weight','scale','storage'):
            with self.subTest(case=case):
                reg,d,r,tp,plans,a=fixture();m=a.qkv_proj;n=a.indexer.index_qk_proj
                if case=='image':reg.rules['profile']='026'
                if case=='eager':r.vllm_config.model_config.enforce_eager=False
                if case=='pcp':r.vllm_config.parallel_config.prefill_context_parallel_size=2
                if case=='lora':r.vllm_config.lora_config=object()
                if case=='mtp':r.vllm_config.speculative_config=object()
                if case=='model':d.config.model_type='qwen3_5_text'
                if case=='raw_config':d.config.model_type='qwen4_moe_text'
                if case=='layers':d.config.layer_types=['linear_attention']
                if case=='sp':d.use_sequence_parallel=True
                if case=='plans':plans=[]
                if case=='fused':a.fuse_indexer_projection=True
                if case=='gate':a.attn_output_gate=False
                if case=='indexer':type(a.indexer).__module__='plugin'
                if case=='class':type(m).__module__='plugin'
                if case=='tp':m.tp_size=2
                if case=='rank':m.tp_rank=0
                if case=='gather':m.gather_output=True
                if case=='chunk':m._chunk_size=8
                if case=='scheme':m.quant_method.quant_method.act_quant_type=torch.float8_e4m3fn
                if case=='shared_scheme':n.quant_method.quant_method=m.quant_method.quant_method
                if case=='weight':m.weight=torch.ones((3,8),dtype=torch.int8)
                if case=='scale':m.weight_scale=torch.ones(8,dtype=torch.float32)
                if case=='storage':n.weight=m.weight
                with patch('fault_injection.b3.shared_prepared_runtime.groups',return_value=plans),self.assertRaises(ValueError):protocol.check(reg,d,r,tp_group=tp)

    def test_fused_projection_is_one_exact_numeric_reader(self):
        reg,d,r,tp,plans,a=fixture();a.fuse_indexer_projection=True
        old=a.qkv_proj
        cls=type('AscendQwen4ExpQSAQKVIndexerLinear',(type(old),),{'__module__':'vllm_ascend.models.qwen4_exp.qsa'})
        fused=cls();fused.__dict__.update(old.__dict__);a.qkv_proj=fused
        a.q_size=1;a.kv_size=1;a.main_qkv_size=4;a.index_qk_size=4
        fused.output_sizes=[8,4,4,16];fused.output_size_per_partition=8
        def project(self,*args):return None
        type(a)._project_qkv_indexer_gate=project
        del a.indexer.index_qk_proj
        with patch('fault_injection.b3.shared_prepared_runtime.groups',return_value=[]):
            self.assertEqual(protocol.check(reg,d,r,tp_group=tp),[fused])
            self.assertEqual(protocol.fused_sites(reg.model),{id(fused)})
            for key,value in [('main_qkv_size',5),('index_qk_size',3)]:
                oldvalue=getattr(a,key);setattr(a,key,value)
                with self.assertRaisesRegex(ValueError,'PARTITION'):protocol.check(reg,d,r,tp_group=tp)
                setattr(a,key,oldvalue)
            fused.output_sizes=[8,4,4,12]
            with self.assertRaisesRegex(ValueError,'PARTITION'):protocol.check(reg,d,r,tp_group=tp)
            fused.output_sizes=[8,4,4,16];a.indexer.index_qk_proj=object()
            with self.assertRaisesRegex(ValueError,'SEPARATE_READER'):protocol.check(reg,d,r,tp_group=tp)

    def test_exact_target_cohort(self):
        reg,d,r,tp,plans,a=fixture();expected=[a.qkv_proj,a.indexer.index_qk_proj]
        with patch.object(protocol,'check',return_value=expected):
            protocol.targets(reg,{},list(zip(('main','side'),expected)))
            for pairs in ([],[('main',expected[0])],[('main',expected[0]),('side',object())]):
                with self.assertRaisesRegex(ValueError,'TARGET_COHORT_CHANGED'):protocol.targets(reg,{},pairs)

    def test_six_supported_variants_and_two_explicit_exclusions(self):
        from fault_injection.b3.component_registry import ComponentRegistry
        from fault_injection.b3.component_rules import REGISTRY
        from fault_injection.b3.recipes import recipe
        full='vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration'
        module,name=full.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS())
        image=next(k for k,v in REGISTRY['images'].items() if v['profile']=='qwen4');rules=REGISTRY['images'][image]
        decl=rules['model_role_wiring'][full]['decoder.dynamic_quant_projection'];self.assertEqual(len(decl['reviewed_internal_names']),6)
        ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
        reg=ComponentRegistry(image,model=model,runner=NS())
        with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch.object(protocol,'check'),patch.object(protocol,'targets') as targets,patch('fault_injection.b3.shared_prepared_runtime.groups',return_value=[]):
            for name in decl['reviewed_internal_names']:self.assertTrue(reg.preflight(recipe(name)[0],[('real',object())])['eligible_for_role_trial'])
            self.assertEqual(targets.call_count,6)
            for name in ('b3.row7.projection_input_loss','b3.row31.requant_path'):
                with self.assertRaisesRegex(ValueError,'VARIANT_COMPOSITION'):reg.preflight(recipe(name)[0],[('real',object())])


if __name__=='__main__':unittest.main()
