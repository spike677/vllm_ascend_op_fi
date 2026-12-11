import sys
import unittest
from types import SimpleNamespace as NS, FunctionType, MethodType
from unittest.mock import patch
import torch
from fault_injection.b3.qwen_dense_protocol import check
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.recipes import recipe


def fixture(profile):
    def template(self,*args,**kwargs):return None
    def fn(module,name,globals=None):
        f=FunctionType(template.__code__,globals or {});f.__module__=module;f.__qualname__=name;return f
    lm='vllm.model_executor.models.qwen3_next' if profile=='026' else 'vllm_ascend.patch.worker.patch_qwen3_5'
    ln='Qwen3NextDecoderLayer.forward' if profile=='026' else 'AscendQwen3_5DecoderLayer.forward'
    mm='vllm.model_executor.models.'+('qwen2_moe' if profile=='026' else 'qwen3_moe');mn='Qwen2MoeMLP' if profile=='026' else 'Qwen3MoeMLP'
    def selector(down):return getattr(down,'_input_quant_key',None)
    helper=fn('fusion','helper',{'get_input_quant_key':selector})
    mlp_cls=type(mn,(),{'__module__':mm,'forward':fn(mm,mn+'.forward',{'maybe_fused_act_quant':helper})})
    layer_cls=type('Qwen3_5DecoderLayer',(),{'__module__':'vllm.model_executor.models.qwen3_5','forward':fn(lm,ln)})
    layers=[]
    for kind in ('full_attention','linear_attention'):
        m=mlp_cls();m.expert_gate=None;m.down_proj=NS()
        l=layer_cls();l.mlp=m;l.layer_type=kind;l.layer_scale=False;l.use_attn_reduce_scatter_for_moe=False;layers.append(l)
    d=NS(layers=layers,start_layer=0,end_layer=2,aux_hidden_state_layers=(),use_sequence_parallel=False,config=NS(model_type='qwen3_5_text',hidden_act='silu',num_hidden_layers=2))
    r=NS(vllm_config=NS(model_config=NS(enforce_eager=True,dtype=torch.bfloat16),parallel_config=NS(pipeline_parallel_size=1,data_parallel_size=1,prefill_context_parallel_size=1,decode_context_parallel_size=1),speculative_config=None))
    reg=NS(rules={'profile':profile},source=lambda obj:{})
    fusion=NS(fused_act_quant=NS(maybe_fused_act_quant=helper),quant_activation=NS(get_input_quant_key=selector))
    return reg,d,r,fusion


class Tests(unittest.TestCase):
    def test_two_images_exact_dense_branch(self):
        for profile in ('026','qwen4'):
            reg,d,r,fusion=fixture(profile)
            with patch.dict(sys.modules,{'vllm.model_executor.layers.fusion':fusion}):
                check(reg,d,r);check(reg,d,r,activation=True)

    def test_extra_consumers_partial_layers_and_other_modes_refused(self):
        for case in ('aux','sp','layer_sp','scale','expert','dtype','eager','pp','spec','config','count','start','end','type'):
            with self.subTest(case=case):
                reg,d,r,_=fixture('026')
                if case=='aux':d.aux_hidden_state_layers=(1,)
                if case=='sp':d.use_sequence_parallel=True
                if case=='layer_sp':d.layers[0].use_attn_reduce_scatter_for_moe=True
                if case=='scale':d.layers[0].layer_scale=True
                if case=='expert':d.layers[0].mlp.expert_gate=object()
                if case=='dtype':r.vllm_config.model_config.dtype=torch.float16
                if case=='eager':r.vllm_config.model_config.enforce_eager=False
                if case=='pp':r.vllm_config.parallel_config.pipeline_parallel_size=2
                if case=='spec':r.vllm_config.speculative_config=object()
                if case=='config':d.config.model_type='qwen3_5_moe_text'
                if case=='count':d.config.num_hidden_layers=3
                if case=='start':d.start_layer=1
                if case=='end':d.end_layer=1
                if case=='type':d.layers[0].mlp=NS()
                with self.assertRaises(ValueError):check(reg,d,r)

    def test_effective_callable_must_match_selected_source(self):
        for case in ('instance','wrong_source'):
            reg,d,r,_=fixture('026');layer=d.layers[0]
            if case=='instance':layer.forward=MethodType(lambda self:None,layer)
            else:type(layer).forward.__qualname__='AscendQwen3_5DecoderLayer.forward'
            with self.assertRaisesRegex(ValueError,'CALLABLE'):check(reg,d,r)

    def test_fused_activation_cannot_reuse_plain_act_fn_join(self):
        reg,d,r,fusion=fixture('qwen4');d.layers[0].mlp.down_proj._input_quant_key='FP8'
        with patch.dict(sys.modules,{'vllm.model_executor.layers.fusion':fusion}):
            check(reg,d,r)  # whole MLP output is independent of internal fusion
            with self.assertRaisesRegex(ValueError,'FUSED_ACTIVATION'):check(reg,d,r,activation=True)
            d.layers[0].mlp.down_proj._input_quant_key=None
            fusion.quant_activation.get_input_quant_key=lambda x:None
            with self.assertRaisesRegex(ValueError,'SELECTOR_CHANGED'):check(reg,d,r,activation=True)

    def test_each_named_variant_uses_new_requirement(self):
        for image,rules in REGISTRY['images'].items():
            clsname='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if rules['profile']=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration'
            module,name=clsname.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS())
            reg=ComponentRegistry(image,model=model,runner=NS());n=0
            for role in ('decoder.input_and_post_attention_norm','decoder.swiglu_output','decoder.mlp_output'):
                decl=rules['model_role_wiring'][clsname][role]
                ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
                with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.qwen_dense_protocol.check') as guard:
                    for name in decl['reviewed_internal_names']:
                        got=reg.preflight(recipe(name)[0],[('real.target',object())]);self.assertTrue(got['eligible_for_role_trial']);n+=1
                        self.assertEqual(guard.call_args.kwargs['activation'],role=='decoder.swiglu_output')
            self.assertEqual(n,5)

if __name__=='__main__':unittest.main()
