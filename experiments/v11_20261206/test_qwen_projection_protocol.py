import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS,MethodType
import torch
from test_qwen_dense_protocol import fixture as dense_fixture
from fault_injection.b3 import qwen_projection_protocol as protocol
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.recipes import recipe


def fixture(profile='026'):
    reg,d,r,fusion=dense_fixture(profile)
    def forward(self,*args,**kwargs):return None
    def apply(self,*args,**kwargs):return None
    def project(kind):
        cls=type('Ascend'+kind+'ParallelLinear',(),{'__module__':'vllm_ascend.ops.linear','forward':forward});m=cls()
        m.custom_op=None;m._chunk_size=0;m.tp_size=4;m.tp_rank=2;m.return_bias=True;m.input_is_parallel=True;m.reduce_results=True;m.gather_output=False
        sm='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if profile=='026' else 'w8a8.w8a8_dynamic')
        sc=type('AscendW8A8DynamicLinearMethod',(),{'__module__':sm,'apply':apply});s=sc();s.act_quant_type=torch.int8
        outer=type('AscendLinearMethod',(),{'apply':apply})();outer.quant_method=s;m.quant_method=outer
        m.weight=torch.ones((4,8),dtype=torch.int8);m.weight_scale=torch.ones(8,dtype=torch.bfloat16)
        return m
    attention=type('Attention',(),{'forward':forward})
    for l in d.layers:
        l.mlp.gate_up_proj=project('MergedColumn');l.mlp.down_proj=project('Row')
        a=attention()
        if l.layer_type=='full_attention':a.o_proj=project('Row');l.self_attn=a
        else:a.out_proj=project('Row');l.linear_attn=a
    return reg,d,r,fusion,NS(world_size=4,rank_in_group=2)


class Tests(unittest.TestCase):
    def test_actual_tp4_fixture_and_precise_contract_subset(self):
        for profile in ('026','qwen4'):
            reg,d,r,fusion,tp=fixture(profile)
            with patch.dict('sys.modules',{'vllm.model_executor.layers.fusion':fusion}):
                self.assertEqual(len(protocol.check(reg,d,r,'decoder.dynamic_quant_projection',tp_group=tp)),6)
                self.assertEqual(protocol.check(reg,d,r,'attention.output_projection',tp_group=tp),[d.layers[0].self_attn.o_proj])
                self.assertEqual(protocol.check(reg,d,r,'decoder.final_mlp_output_projection.last_valid_token',tp_group=tp),[d.layers[-1].mlp.down_proj])

    def test_wrong_execution_storage_or_collective_branch_refused(self):
        for case in ('custom','chunk','tp','rank','reduce','return','gather','dtype','scale','scheme','alias','method'):
            with self.subTest(case=case):
                reg,d,r,fusion,tp=fixture();m=d.layers[0].mlp.gate_up_proj;n=d.layers[0].mlp.down_proj
                if case=='custom':m.custom_op=lambda:None
                if case=='chunk':m._chunk_size=1
                if case=='tp':m.tp_size=2
                if case=='rank':m.tp_rank=0
                if case=='reduce':n.reduce_results=False
                if case=='return':m.return_bias=False
                if case=='gather':m.gather_output=True
                if case=='dtype':m.weight=m.weight.float()
                if case=='scale':m.weight_scale=torch.ones(7,dtype=torch.bfloat16)
                if case=='scheme':n.quant_method.quant_method=m.quant_method.quant_method
                if case=='alias':n.weight=m.weight
                if case=='method':m.forward=MethodType(lambda self:None,m)
                with self.assertRaises(ValueError):protocol.check(reg,d,r,'decoder.dynamic_quant_projection',tp_group=tp)

    def test_extra_or_missing_candidate_cannot_reuse_proof(self):
        reg,d,r,_,tp=fixture();reg.model=NS(language_model=NS(model=d));reg.runner=r
        expected=[d.layers[0].mlp.down_proj]
        with patch.object(protocol,'check',return_value=expected):
            protocol.targets(reg,{'scope':'x'},[('a',expected[0])])
            for pairs in ([],[('a',object())],[('a',expected[0]),('b',object())]):
                with self.assertRaisesRegex(ValueError,'TARGET_SET_CHANGED'):protocol.targets(reg,{'scope':'x'},pairs)

    def test_all_exact_named_variants_use_new_gates(self):
        for image,rules in REGISTRY['images'].items():
            full='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if rules['profile']=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration'
            module,name=full.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS());model.named_modules=lambda:[('',model)]
            reg=ComponentRegistry(image,model=model,runner=NS());count=0
            for role in ('decoder.generic_activation','decoder.dynamic_quant_projection','attention.output_projection','decoder.final_mlp_output_projection.last_valid_token'):
                decl=rules['model_role_wiring'][full][role];ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
                with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.qwen_dense_protocol.check') as dense,patch.object(protocol,'check') as projections,patch.object(protocol,'targets') as targets:
                    for name in decl['reviewed_internal_names']:
                        result=reg.preflight(recipe(name)[0],[('real.target',object())]);self.assertTrue(result['eligible_for_role_trial']);count+=1
                    if role=='decoder.generic_activation':self.assertEqual(dense.call_count,7);targets.assert_not_called()
                    else:self.assertEqual(targets.call_count,len(decl['reviewed_internal_names']))
                    with self.assertRaisesRegex(ValueError,'VARIANT_COMPOSITION'):reg.preflight({'name':'foreign','scope':role},[('real',object())])
            self.assertEqual(count,23)

    def test_qwen_collective_and_v1_sampler_source_joins(self):
        for image,rules in REGISTRY['images'].items():
            full='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if rules['profile']=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration'
            module,name=full.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS())
            reg=ComponentRegistry(image,model=model,runner=NS());count=0
            roles=['tp.collective_buffers']+(['sampler.exponential_noise'] if rules['profile']=='026' else [])
            for role in roles:
                decl=rules['model_role_wiring'][full][role];ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
                with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.collective_protocol.check') as collective,patch('fault_injection.b3.sampling_protocol.check') as sampling:
                    for name in decl['reviewed_internal_names']:
                        got=reg.preflight(recipe(name)[0],[('@tp' if role=='tp.collective_buffers' else '@runner.sampler',object())]);self.assertTrue(got['eligible_for_role_trial']);count+=1
                    self.assertEqual((collective if role=='tp.collective_buffers' else sampling).call_count,len(decl['reviewed_internal_names']))
            self.assertEqual(count,3 if rules['profile']=='026' else 2)

if __name__=='__main__':unittest.main()
