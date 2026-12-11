import unittest
import types
import torch
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.b3 import mla_module_protocol as protocol
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.recipes import recipe


def make():
    def forward(self,*args,**kwargs):return None
    def obj(name):return type(name,(),{'__module__':'vllm.model_executor.models.deepseek_v2','forward':forward})()
    layers=[]
    for name in ('DeepseekV2MLP','DeepseekV2MoE'):
        layer=obj('DeepseekV2DecoderLayer');layer.mlp=obj(name);layer.mlp.is_sequence_parallel=False
        layer.self_attn=obj('DeepseekV2MLAAttention');layers.append(layer)
    return NS(source=lambda obj:{}),NS(layers=layers,start_layer=0,end_layer=2,config=NS(num_hidden_layers=2),aux_hidden_state_layers=()),NS(vllm_config=NS(model_config=NS(dtype=torch.bfloat16)))


class MLAModuleProtocolTests(unittest.TestCase):
    def test_dense_and_whole_moe_are_distinct_from_internal_activation(self):
        reg,decoder,runner=make()
        with patch('fault_injection.b3.mla_norm_protocol.check') as base:
            protocol.check(reg,decoder,runner);base.assert_called_once_with(reg,decoder,runner)

    def test_partial_layers_extra_consumers_fp16_and_wrappers_rejected(self):
        for case in ('dtype','start','end','count','aux','scale','sp','foreign','wrapper'):
            with self.subTest(case=case):
                reg,decoder,runner=make()
                if case=='dtype':runner.vllm_config.model_config.dtype=torch.float16
                if case=='start':decoder.start_layer=1
                if case=='end':decoder.end_layer=1
                if case=='count':decoder.config.num_hidden_layers=3
                if case=='aux':decoder.aux_hidden_state_layers=(1,)
                if case=='scale':decoder.config.llama_4_scaling={}
                if case=='sp':decoder.layers[1].mlp.is_sequence_parallel=True
                if case=='foreign':decoder.layers[1].mlp=NS()
                if case=='wrapper':decoder.layers[1].mlp.forward=types.MethodType(lambda self:None,decoder.layers[1].mlp)
                with patch('fault_injection.b3.mla_norm_protocol.check'),self.assertRaises(ValueError):protocol.check(reg,decoder,runner)

    def test_eight_exact_variant_gates_and_sampling_join(self):
        cls=type('DeepseekV2ForCausalLM',(),{'__module__':'vllm.model_executor.models.deepseek_v2'});key=cls.__module__+'.'+cls.__name__
        for image,rules in REGISTRY['images'].items():
            total=0
            for role in ('decoder.mlp_output','decoder.generic_activation','sampler.exponential_noise'):
                if role=='sampler.exponential_noise' and rules['profile']=='qwen4':
                    self.assertNotIn(role,rules['model_role_wiring'][key]);continue
                decl=rules['model_role_wiring'][key][role];ref=next(r for r in decl['source_evidence'] if r['path']=='vllm/model_executor/models/deepseek_v2.py')
                model=cls();model.model=NS(layers=[]);reg=ComponentRegistry(image,model=model,runner=NS())
                guard='sampling_protocol' if role=='sampler.exponential_noise' else 'mla_module_protocol'
                with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.'+guard+'.check') as check:
                    for name in decl['reviewed_internal_names']:
                        result=reg.preflight(recipe(name)[0],[('real.module',object())]);self.assertTrue(result['eligible_for_role_trial']);total+=1
                    self.assertEqual(check.call_count,len(decl['reviewed_internal_names']))
                    with self.assertRaisesRegex(ValueError,'VARIANT_COMPOSITION'):reg.preflight({'name':'foreign','scope':role},[('real',object())])
            self.assertEqual(total,9 if rules['profile']=='026' else 8)
