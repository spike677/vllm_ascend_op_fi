import unittest
from types import SimpleNamespace as NS,FunctionType
from unittest.mock import patch
import torch
from fault_injection.b3.qwen_vision_protocol import check,targets
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.recipes import recipe


def fixture():
    def template(self,*args,**kwargs):pass
    def fn(module,qualname):
        f=FunctionType(template.__code__,{});f.__module__=module;f.__qualname__=qualname;return f
    vm='vllm.model_executor.models.qwen3_vl'
    vis=type('Qwen3_VisionTransformer',(),{'__module__':vm,'forward':fn(vm,'Qwen3_VisionTransformer.forward')})()
    embed=type('Qwen3_VisionPatchEmbed',(),{'__module__':vm,'forward':fn(vm,'Qwen3_VisionPatchEmbed.forward')})()
    cm='vllm_ascend.ops.conv'
    conv=type('AscendConv3dLayer',(),{'__module__':cm,'forward_oot':fn(cm,'AscendConv3dLayer.forward_oot'),'_forward_conv':fn('vllm.model_executor.layers.conv','Conv3dLayer._forward_conv')})()
    conv.weight=torch.ones((8,3,2,16,16),dtype=torch.bfloat16);conv.training=False;conv._forward_method=conv.forward_oot
    conv.stride=(2,16,16);conv.padding=(0,0,0);conv.dilation=(1,1,1);conv.groups=1
    embed.proj=conv;embed.patch_size=16;embed.temporal_patch_size=2;embed.hidden_size=8;embed.training=False
    vis.patch_embed=embed;vis.training=False;model=NS(visual=vis)
    runner=NS(vllm_config=NS(model_config=NS(enforce_eager=True,dtype=torch.bfloat16,multimodal_config=NS(mm_encoder_tp_mode='weights')),parallel_config=NS(pipeline_parallel_size=1,data_parallel_size=1,prefill_context_parallel_size=1,decode_context_parallel_size=1),compilation_config=NS(cudagraph_mm_encoder=False,compile_mm_encoder=False)))
    reg=NS(source=lambda obj:{},model=model,runner=runner)
    return reg,model,runner,conv


class Tests(unittest.TestCase):
    def test_actual_oot_and_exact_projection(self):
        reg,m,r,c=fixture();self.assertIs(check(reg,m,r),c)
        targets(reg,{},[('visual.patch_embed.proj',c)])
        # Upstream native linear option does not select Ascend forward_oot.
        c.enable_linear=True;self.assertIs(check(reg,m,r),c)

    def test_missing_tower_and_alternate_dispatch_refused(self):
        for case in ('tower','oot','method','geometry','weight','training','hidden','target'):
            reg,m,r,c=fixture()
            if case=='tower':m.visual=None
            if case=='oot':c._forward_method=c._forward_conv
            if case=='method':c._forward_conv=lambda x:x
            if case=='geometry':c.stride=(1,16,16)
            if case=='weight':c.weight=c.weight.to(torch.float16)
            if case=='training':m.visual.training=True
            if case=='hidden':m.visual.patch_embed.hidden_size=9
            with self.subTest(case=case),self.assertRaises(ValueError):
                if case=='target':targets(reg,{},[('other.proj',c)])
                else:check(reg,m,r)

    def test_compiled_and_sharded_encoder_refused(self):
        for case in ('eager','dtype','pp','dp','encoder_dp','compile','capture'):
            reg,m,r,c=fixture();cfg=r.vllm_config
            if case=='eager':cfg.model_config.enforce_eager=False
            if case=='dtype':cfg.model_config.dtype=torch.float16
            if case=='pp':cfg.parallel_config.pipeline_parallel_size=2
            if case=='dp':cfg.parallel_config.data_parallel_size=2
            if case=='encoder_dp':cfg.model_config.multimodal_config.mm_encoder_tp_mode='data'
            if case=='compile':cfg.compilation_config.compile_mm_encoder=True
            if case=='capture':cfg.compilation_config.cudagraph_mm_encoder=True
            with self.subTest(case=case),self.assertRaises(ValueError):check(reg,m,r)

    def test_named_variants_share_exact_visual_gate(self):
        for image,rules in REGISTRY['images'].items():
            clsname='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if rules['profile']=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration'
            module,name=clsname.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS())
            reg=ComponentRegistry(image,model=model,runner=NS());decl=rules['model_role_wiring'][clsname]['vision.patch_conv3d']
            ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
            with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.qwen_vision_protocol.check') as guard,patch('fault_injection.b3.qwen_vision_protocol.targets') as target:
                for name in decl['reviewed_internal_names']:
                    got=reg.preflight(recipe(name)[0],[('visual.patch_embed.proj',object())]);self.assertTrue(got['eligible_for_role_trial']);guard.assert_called();target.assert_called()
                self.assertEqual(len(decl['reviewed_internal_names']),7)


if __name__=='__main__':unittest.main()
