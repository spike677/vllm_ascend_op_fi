"""Verify the actual Python exponential-noise sampling branch."""
import inspect
from .unreviewed_path import UnreviewedPath


def require(ok, code):
    if not ok:raise UnreviewedPath('M2_SAMPLING_'+code)


def check(registry,runner,*,batch_invariant=None,ascend_config=None):
    require(runner is not None,'RUNNER_REQUIRED')
    cfg=getattr(runner,'vllm_config',None)
    require(getattr(getattr(cfg,'model_config',None),'enforce_eager',None) is True,'EAGER_REQUIRED')
    require(getattr(getattr(cfg,'parallel_config',None),'pipeline_parallel_size',None)==1,'PP1_REQUIRED')
    require(getattr(cfg,'speculative_config',None) is None,'SPECULATIVE_UNREVIEWED')
    sampler=getattr(runner,'sampler',None);topk=getattr(sampler,'topk_topp_sampler',None)
    module='vllm_ascend.sample.sampler'
    require(type(sampler).__module__==module and type(sampler).__name__=='AscendSampler','V1_SAMPLER_REQUIRED')
    require(type(topk).__module__==module and type(topk).__name__=='AscendTopKTopPSampler','TOPK_IMPLEMENTATION_CHANGED')
    for obj in (sampler,topk):registry.source(type(obj))
    custom_dispatch=hasattr(topk,'_forward_method')
    for attr in (('forward','forward_native','_forward_method') if custom_dispatch else ('forward','forward_native')):
        fn=getattr(topk,attr,None);func=getattr(fn,'__func__',None)
        require(func is not None and getattr(fn,'__self__',None) is topk and
            inspect.getattr_static(type(topk),getattr(func,'__name__',''),None) is func,'CALLABLE_BINDING_CHANGED')
        registry.source(func)
    if custom_dispatch:
        require(topk._forward_method.__func__.__name__ in ('forward_native','forward_oot'),'DISPATCH_UNREVIEWED')
    else:
        # Current TopKTopPSampler is nn.Module, whose constructor installs a
        # plain bound native method. No wrapper/unwrapping exception is used.
        require(topk.forward.__func__ is inspect.getattr_static(type(topk),'forward_native',None),'DISPATCH_UNREVIEWED')
    if batch_invariant is None:
        import vllm.envs as envs
        batch_invariant=envs.VLLM_BATCH_INVARIANT
    if ascend_config is None:
        from vllm_ascend.ascend_config import get_ascend_config
        ascend_config=get_ascend_config()
    require(batch_invariant is False,'BATCH_INVARIANT_FALLBACK_UNREVIEWED')
    require(getattr(ascend_config,'enable_reduce_sample',None) is False,'REDUCE_SAMPLE_UNREVIEWED')
