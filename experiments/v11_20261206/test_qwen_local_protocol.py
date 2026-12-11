import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS,FunctionType
import torch
from test_qwen_projection_protocol import fixture as projection_fixture
from fault_injection.b3 import qwen_local_protocol as protocol


def fixture(profile):
    reg,d,r,fusion,tp=projection_fixture(profile)
    def template(self,*args,**kwargs):return None
    def parent(module,name):
        fn=FunctionType(template.__code__,{});fn.__module__=module;fn.__qualname__=name+'.forward'
        return type(name,(),{'__module__':module,'forward':fn})()
    d.config.hidden_size=4;d.config.layer_types=[l.layer_type for l in d.layers]
    for l in d.layers:
        def norm():
            n=parent('vllm_ascend.ops.layernorm','AscendRMSNorm');n.weight=torch.ones(4,dtype=torch.bfloat16);return n
        l.input_layernorm=norm();l.post_attention_layernorm=norm()
        l.mlp.gate_up_proj.input_size_per_partition=4
        def col(kind='MergedColumn'):
            m=copy.deepcopy(l.mlp.gate_up_proj)
            if kind=='QKV':m.__class__=type('AscendQKVParallelLinear',(),{'__module__':'vllm_ascend.ops.linear','forward':type(m).forward})
            return m
        if l.layer_type=='full_attention':
            a=parent('vllm_ascend.patch.worker.patch_qwen3_5','AscendQwen3NextAttention');a.qkv_proj=col('QKV');l.self_attn=a
        else:
            a=parent('vllm_ascend.'+('ops.gdn' if profile=='026' else 'attention.gdn'),'AscendGatedDeltaNetAttention')
            a.gqa_interleaved_layout=False;a.out_proj=NS(pcp_group=None);a.in_proj_qkvz=col();a.in_proj_ba=col();l.linear_attn=a
    return reg,d,r,tp


class Tests(unittest.TestCase):
    def test_two_images_columns_and_native_input(self):
        for image in ('026','qwen4'):
            reg,d,r,tp=fixture(image)
            with patch('fault_injection.b3.native.configuration') as config:
                cols=protocol.check(reg,d,r,'decoder.local_column_projection',tp_group=tp)
                self.assertEqual(len(cols),5);config.assert_not_called()
                native=protocol.check(reg,d,r,'decoder.native_residual_projection',tp_group=tp)
                self.assertEqual(cols,native);config.assert_called_once()

    def test_unreviewed_branch_or_geometry_is_refused(self):
        for case in ('lora','split','interleaved','pcp','layer','source','gather','tp','width','norm','alias'):
            with self.subTest(case=case):
                reg,d,r,tp=fixture('qwen4');a=d.layers[-1].linear_attn
                if case=='lora':r.vllm_config.lora_config=object()
                if case=='split':a.in_proj_qkv=object()
                if case=='interleaved':a.gqa_interleaved_layout=True
                if case=='pcp':a.out_proj.pcp_group=object()
                if case=='layer':d.config.layer_types.reverse()
                if case=='source':type(a).forward.__module__='plugin'
                if case=='gather':a.in_proj_ba.gather_output=True
                if case=='tp':a.in_proj_ba.tp_size=2
                if case=='width':a.in_proj_ba.input_size_per_partition=8
                if case=='norm':d.layers[0].input_layernorm.weight=torch.ones(8,dtype=torch.bfloat16)
                if case=='alias':a.in_proj_ba.weight=a.in_proj_qkvz.weight
                with patch('fault_injection.b3.native.configuration'),self.assertRaises(ValueError):
                    protocol.check(reg,d,r,'decoder.native_residual_projection',tp_group=tp)

    def test_untrusted_native_library_and_extra_targets_refused(self):
        reg,d,r,tp=fixture('026');reg.model=NS(language_model=NS(model=d));reg.runner=r
        with patch('fault_injection.b3.native.configuration',side_effect=ValueError('library')):
            with self.assertRaisesRegex(ValueError,'library'):protocol.check(reg,d,r,'decoder.native_residual_projection',tp_group=tp)
        expected=[d.layers[0].mlp.gate_up_proj]
        with patch.object(protocol,'check',return_value=expected):
            protocol.targets(reg,{'scope':'x'},[('real',expected[0])])
            for pairs in ([],[('x',object())],[('real',expected[0]),('extra',object())]):
                with self.assertRaisesRegex(ValueError,'TARGET_SET_CHANGED'):protocol.targets(reg,{'scope':'x'},pairs)

    def test_exact_variants_reach_protocol_and_target_guards(self):
        from fault_injection.b3.component_registry import ComponentRegistry
        from fault_injection.b3.component_rules import REGISTRY
        from fault_injection.b3.recipes import recipe
        for image,rules in REGISTRY['images'].items():
            full='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if rules['profile']=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration'
            module,name=full.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS())
            reg=ComponentRegistry(image,model=model,runner=NS())
            for role,name in (('decoder.local_column_projection','b3.row39.accumulation_range'),('decoder.native_residual_projection','b3.row20.input_buffer_swap')):
                decl=rules['model_role_wiring'][full][role]
                self.assertEqual(decl['reviewed_internal_names'],[name])
                ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
                with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch.object(protocol,'check') as check,patch.object(protocol,'targets') as targets:
                    got=reg.preflight(recipe(name)[0],[('real',object())]);self.assertTrue(got['eligible_for_role_trial'])
                    check.assert_called_once();targets.assert_called_once()
                    with self.assertRaisesRegex(ValueError,'VARIANT_COMPOSITION'):reg.preflight({'name':'foreign','scope':role},[('real',object())])


if __name__=='__main__':unittest.main()
