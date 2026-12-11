"""Bind the real Qwen visual Conv3d and its selected CustomOp dispatch."""
import torch
from .qwen_dense_protocol import bound
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_QWEN_VISION_'+code)


def check(registry,model,runner):
    cfg=getattr(runner,'vllm_config',None);mc=getattr(cfg,'model_config',None);pc=getattr(cfg,'parallel_config',None)
    require(getattr(mc,'enforce_eager',None) is True and getattr(mc,'dtype',None)==torch.bfloat16,'EAGER_BF16_REQUIRED')
    require(pc is not None and all(getattr(pc,n,None)==1 for n in ('pipeline_parallel_size','data_parallel_size','prefill_context_parallel_size','decode_context_parallel_size')),'PARALLEL_BRANCH_UNREVIEWED')
    mm=getattr(mc,'multimodal_config',None);comp=getattr(cfg,'compilation_config',None)
    require(getattr(mm,'mm_encoder_tp_mode',None) in (None,'weights'),'ENCODER_DP_UNREVIEWED')
    require(comp is not None and getattr(comp,'cudagraph_mm_encoder',None) is False and getattr(comp,'compile_mm_encoder',None) is False,'ENCODER_GRAPH_UNREVIEWED')
    visual=getattr(model,'visual',None);embed=getattr(visual,'patch_embed',None);projection=getattr(embed,'proj',None)
    require(visual is not None and embed is not None and projection is not None,'VISUAL_TOWER_REQUIRED')
    bound(registry,visual,'forward','vllm.model_executor.models.qwen3_vl','Qwen3_VisionTransformer.forward')
    bound(registry,embed,'forward','vllm.model_executor.models.qwen3_vl','Qwen3_VisionPatchEmbed.forward')
    require(getattr(embed,'patch_size',None)==16 and getattr(embed,'temporal_patch_size',None)==2,'PATCH_GEOMETRY_REQUIRED')
    require(type(projection).__module__=='vllm_ascend.ops.conv' and type(projection).__name__=='AscendConv3dLayer','ASCEND_CONV_REQUIRED')
    oot=bound(registry,projection,'forward_oot','vllm_ascend.ops.conv','AscendConv3dLayer.forward_oot')
    bound(registry,projection,'_forward_conv','vllm.model_executor.layers.conv','Conv3dLayer._forward_conv')
    actual=getattr(projection,'_forward_method',None)
    require(getattr(actual,'__self__',None) is projection and getattr(actual,'__func__',None) is oot,'OOT_SELECTION_CHANGED')
    from .vision import validate
    validate(projection)
    require(projection.weight.dtype==torch.bfloat16 and projection.weight.shape[0]==embed.hidden_size,'WEIGHT_REPRESENTATION_CHANGED')
    require(tuple(projection.stride)==(2,16,16) and tuple(projection.padding)==(0,0,0) and tuple(projection.dilation)==(1,1,1) and projection.groups==1,'CONV_GEOMETRY_CHANGED')
    require(getattr(visual,'training',None) is False and getattr(embed,'training',None) is False,'INFERENCE_REQUIRED')
    return projection


def targets(registry,definition,pairs):
    projection=check(registry,registry.model,registry.runner)
    require(len(pairs)==1 and pairs[0][1] is projection and pairs[0][0]=='visual.patch_embed.proj','TARGET_CHANGED')
