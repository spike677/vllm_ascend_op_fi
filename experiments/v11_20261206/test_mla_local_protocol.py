import unittest
import types
import torch
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.b3 import mla_local_protocol as protocol
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.recipes import recipe


def make(profile='026'):
    def forward(self,*args,**kwargs):return None
    def apply(self,*args,**kwargs):return None
    def act_forward(self,x):return x
    act_cls=type('AscendSiluAndMul',(),dict(__module__='vllm_ascend.ops.activation',forward_oot=act_forward))
    scheme_cls=type('AscendW8A8DynamicLinearMethod',(),dict(__module__='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if profile=='026' else 'w8a8.w8a8_dynamic'),apply=apply))
    outer_cls=type('Outer',(),dict(apply=apply))
    def proj(kind):
        obj=type('Ascend'+kind+'ParallelLinear',(),dict(__module__='vllm_ascend.ops.linear',forward=forward))()
        obj.custom_op=None;obj._chunk_size=0;obj.tp_size=2;obj.tp_rank=1;obj.return_bias=True;obj.input_is_parallel=True;obj.gather_output=False
        obj.quant_method=outer_cls();obj.quant_method.quant_method=scheme_cls();obj.quant_method.quant_method.act_quant_type=torch.int8
        obj.weight=torch.ones(4,6,dtype=torch.int8);obj.weight_scale=torch.ones(6,dtype=torch.bfloat16)
        return obj
    def dense():
        obj=type('DeepseekV2MLP',(),dict(__module__='vllm.model_executor.models.deepseek_v2',forward=forward))()
        obj.gate_up_proj=proj('MergedColumn');obj.down_proj=proj('Row');obj.act_fn=act_cls();obj.act_fn._forward_method=obj.act_fn.forward_oot
        return obj
    layers=[]
    for idx in range(2):
        att=NS(o_proj=proj('Row'),q_proj=proj('Column'))
        impl=NS(o_proj=att.o_proj,q_proj=att.q_proj);att.mla_attn=NS(mla_attn=NS(impl=impl))
        mlp=dense() if idx==0 else type('DeepseekV2MoE',(),{})();
        if idx:mlp.shared_experts=dense()
        layers.append(NS(self_attn=att,mlp=mlp))
    return NS(rules=dict(profile=profile),source=lambda x:{}),NS(layers=layers,config=NS(q_lora_rank=None)),NS(),NS(world_size=2,rank_in_group=1)


class MLALocalTests(unittest.TestCase):
    def test_dense_and_attention_targets_exclude_shared_executor_boundaries(self):
        for profile in ('026','qwen4'):
            reg,decoder,runner,tp=make(profile)
            with patch('fault_injection.b3.mla_module_protocol.check'):
                result=protocol.check(reg,decoder,runner,tp_group=tp)
            self.assertEqual([len(result[k]) for k in ('decoder.dynamic_quant_projection','decoder.local_column_projection','decoder.swiglu_output')],[4,3,1])
            shared=decoder.layers[1].mlp.shared_experts
            self.assertIn(shared.gate_up_proj,result['excluded']['decoder.dynamic_quant_projection'])
            self.assertNotIn(shared.gate_up_proj,result['decoder.dynamic_quant_projection'])

    def test_changed_alias_shared_storage_and_unreviewed_linear_branch_refuse(self):
        for case in ('q_lora','alias','custom','chunk','tp','return','gather','dtype','scale','scheme','shared_scheme','storage','act','wrapper'):
            with self.subTest(case=case):
                reg,decoder,runner,tp=make();proj=decoder.layers[0].mlp.gate_up_proj
                if case=='q_lora':decoder.config.q_lora_rank=32
                if case=='alias':decoder.layers[0].self_attn.mla_attn.mla_attn.impl.q_proj=object()
                if case=='custom':proj.custom_op=object()
                if case=='chunk':proj._chunk_size=1
                if case=='tp':proj.tp_size=4
                if case=='return':proj.return_bias=False
                if case=='gather':proj.gather_output=True
                if case=='dtype':proj.weight=proj.weight.float()
                if case=='scale':proj.weight_scale=torch.ones(3)
                if case=='scheme':proj.quant_method.quant_method.act_quant_type=torch.float16
                if case=='shared_scheme':proj.quant_method.quant_method=decoder.layers[0].self_attn.q_proj.quant_method.quant_method
                if case=='storage':proj.weight=decoder.layers[0].self_attn.q_proj.weight
                if case=='act':decoder.layers[0].mlp.act_fn._forward_method=lambda x:x
                if case=='wrapper':proj.forward=types.MethodType(lambda self,x:x,proj)
                with patch('fault_injection.b3.mla_module_protocol.check'),self.assertRaises(ValueError):protocol.check(reg,decoder,runner,tp_group=tp)

    def test_expected_target_set_cannot_omit_dense_or_add_shared(self):
        reg,decoder,runner,tp=make();reg.model=NS(model=decoder);reg.runner=runner
        with patch('fault_injection.b3.mla_module_protocol.check'):expected=protocol.check(reg,decoder,runner,tp_group=tp)
        for role in ('decoder.dynamic_quant_projection','decoder.local_column_projection','decoder.swiglu_output'):
            pairs=[(str(i),x) for i,x in enumerate(expected[role])]
            with patch.object(protocol,'check',return_value=expected):
                protocol.targets(reg,dict(scope=role),pairs)
                for bad in (pairs[:-1],pairs+[('shared',expected['excluded'][role][0])],pairs+[pairs[0]]):
                    with self.assertRaisesRegex(ValueError,'TARGET_SET'):protocol.targets(reg,dict(scope=role),bad)

    def test_ten_exact_variant_gates_carry_partial_component_coverage(self):
        cls=type('DeepseekV2ForCausalLM',(),dict(__module__='vllm.model_executor.models.deepseek_v2'));key=cls.__module__+'.'+cls.__name__
        for digest,rules in REGISTRY['images'].items():
            total=0
            for role in ('decoder.dynamic_quant_projection','decoder.local_column_projection','decoder.swiglu_output'):
                decl=rules['model_role_wiring'][key][role];ref=next(r for r in decl['source_evidence'] if r['path']=='vllm/model_executor/models/deepseek_v2.py')
                model=cls();model.model=NS();model.named_modules=lambda:[];reg=ComponentRegistry(digest,model=model,runner=NS())
                with patch.object(reg,'source',return_value=dict(path=ref['path'],sha256=ref['sha256'])),patch.object(protocol,'check'),patch.object(protocol,'targets') as target:
                    for name in decl['reviewed_internal_names']:
                        self.assertTrue(reg.preflight(recipe(name)[0],[('ordinary',object())])['eligible_for_role_trial']);total+=1
                    self.assertEqual(target.call_count,len(decl['reviewed_internal_names']))
                    with self.assertRaisesRegex(ValueError,'VARIANT_COMPOSITION'):reg.preflight(dict(name='foreign',scope=role),[('ordinary',object())])
            self.assertEqual(total,10)

    def test_scope_exclusion_is_reported_before_bind_and_foreign_is_not_silently_dropped(self):
        from test_model_roles import model_fixture
        from fault_injection.b3.model_roles import SemanticTargets
        model,runner=model_fixture();layer=model.language_model.model.layers[0]
        keep=layer.input_layernorm;drop=layer.post_attention_layernorm
        class Rules:
            def role(self,role):return dict(selector=('layers',('input_layernorm','post_attention_layernorm')))
            def selection_scope(self,role):return dict(allowed={id(keep)},excluded={id(drop)},reason='EXPLICIT_COMPONENT_EXCLUSION')
            def bind(self,role,obj):
                if obj is not keep:raise AssertionError('excluded component was bound')
                return dict(source_review='reviewed')
        resolver=SemanticTargets(model,runner=runner,registry=Rules())
        # Restrict this fixture to one layer; the next assertion detects an unlisted candidate.
        resolver.layers=resolver.layers[:1]
        result=resolver.resolve('decoder.input_and_post_attention_norm')
        self.assertEqual([x for _,x in result],[keep]);self.assertEqual(resolver.exclusions['decoder.input_and_post_attention_norm'][0]['reason'],'EXPLICIT_COMPONENT_EXCLUSION')
        resolver=SemanticTargets(model,runner=runner,registry=Rules())
        with self.assertRaisesRegex(ValueError,'COMPONENT_SELECTION_UNREVIEWED'):resolver.resolve('decoder.input_and_post_attention_norm')
