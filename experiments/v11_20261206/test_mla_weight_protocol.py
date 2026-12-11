import unittest
import types
import torch
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.b3 import mla_weight_protocol as protocol
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.recipes import recipe


def make(profile):
    def forward(self,*args,**kwargs):return None
    def apply(self,*args,**kwargs):return None
    cls=type('AscendRowParallelLinear',(),{'__module__':'vllm_ascend.ops.linear','forward':forward})
    sm='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if profile=='026' else 'w8a8.w8a8_dynamic')
    scheme=type('AscendW8A8DynamicLinearMethod',(),{'__module__':sm,'apply':apply,'act_quant_type':torch.int8})()
    outer=type('AscendLinearMethod',(),{'apply':apply})();outer.quant_method=scheme
    projection=cls();projection.custom_op=None;projection.input_is_parallel=True;projection.reduce_results=True;projection.return_bias=True
    projection.tp_size=2;projection.tp_rank=1;projection.weight=torch.ones(8,8,dtype=torch.int8)
    projection.weight_scale=torch.ones(8,dtype=torch.bfloat16);projection.weight_scale_fp32=projection.weight_scale.float();projection.quant_method=outer
    impl=type('Impl',(),{'forward':forward})();impl.o_proj=projection
    layer=NS(self_attn=NS(o_proj=projection,mla_attn=NS(mla_attn=NS(impl=impl))))
    reg=NS(rules={'profile':profile},source=lambda obj:{})
    return reg,NS(layers=[layer]),NS(),NS(world_size=2,rank_in_group=1)


class MLAWeightProtocolTests(unittest.TestCase):
    def test_both_images_and_sparse_rank_identity(self):
        for profile in ('026','qwen4'):
            reg,decoder,runner,group=make(profile)
            with patch('fault_injection.b3.mla_norm_protocol.check') as base:
                protocol.check(reg,decoder,runner,tp_group=group)
                base.assert_called_once_with(reg,decoder,runner)

    def test_actual_alias_storage_scheme_and_callables(self):
        for case in ('alias','custom','tp','input','return','chunk','scheme','dtype','scale','shared','patched','source','base'):
            with self.subTest(case=case):
                reg,decoder,runner,group=make('qwen4');attn=decoder.layers[0].self_attn;p=attn.o_proj
                if case=='alias':attn.mla_attn.mla_attn.impl.o_proj=object()
                if case=='custom':p.custom_op=object()
                if case=='tp':p.tp_rank=0
                if case=='input':p.input_is_parallel=False
                if case=='return':p.return_bias=False
                if case=='chunk':p._chunk_size=4
                if case=='scheme':p.quant_method.quant_method=NS()
                if case=='dtype':p.weight=p.weight.to(torch.bfloat16)
                if case=='scale':p.weight_scale_fp32.add_(1)
                if case=='shared':decoder.layers.append(decoder.layers[0])
                if case=='patched':p.forward=types.MethodType(lambda self:None,p)
                if case=='source':reg.source=lambda obj:(_ for _ in ()).throw(ValueError('bad source'))
                with patch('fault_injection.b3.mla_norm_protocol.check',side_effect=ValueError('bad base') if case=='base' else None),self.assertRaises(ValueError):
                    protocol.check(reg,decoder,runner,tp_group=group)

    def test_all_seven_names_are_joined_and_foreign_name_rejected(self):
        cls=type('DeepseekV2ForCausalLM',(),{'__module__':'vllm.model_executor.models.deepseek_v2'})
        key=cls.__module__+'.'+cls.__name__;role='attention.output_projection'
        for image,rules in REGISTRY['images'].items():
            decl=rules['model_role_wiring'][key][role];self.assertEqual(len(decl['reviewed_internal_names']),7)
            self.assertEqual([p['component'] for p in decl['protocols']],['MLA.o_proj_parameter_reader'])
            ref=next(r for r in decl['source_evidence'] if r['path']=='vllm/model_executor/models/deepseek_v2.py')
            model=cls();model.model=NS(layers=[]);reg=ComponentRegistry(image,model=model,runner=NS())
            with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch.object(protocol,'check') as check:
                for name in decl['reviewed_internal_names']:
                    result=reg.preflight(recipe(name)[0],[('actual.o_proj',object())])
                    self.assertTrue(result['eligible_for_role_trial']);self.assertEqual(result['runtime_requirements'],['mla_projection_weight'])
                self.assertEqual(check.call_count,7)
                with self.assertRaisesRegex(ValueError,'VARIANT_COMPOSITION'):
                    reg.preflight({'name':'unreviewed','scope':role},[('actual.o_proj',object())])
