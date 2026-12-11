"""Bias real exponential noise at its division consumer; preserve RNG and q."""
import inspect
from .stack import SOURCES, source_matches
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

SOURCE_SHA=SOURCES['sampling.exponential']


def validate(runtime):
    sampler_type=type(runtime.runner.sampler)
    if (sampler_type.__module__,sampler_type.__name__)==('vllm.v1.worker.gpu.sample.sampler','Sampler'):
        # This reviewed V2 path creates categorical uniform noise inside the
        # Triton kernel. Logit/seed changes are not exponential-noise operands.
        raise ValueError('B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND')
    import vllm_ascend.sample.sampler as module
    if (type(runtime.runner.sampler).__name__!='AscendSampler' or
            type(runtime.runner.sampler).__module__!=module.__name__ or
            not source_matches(runtime,'sampling.exponential',inspect.getsourcefile(module.random_sample))):
        raise ValueError('B3_SAMPLER_SOURCE_CHANGED')
    return module


class NoiseMode(TorchDispatchMode):
    def __init__(self,runtime,probs):
        super().__init__();self.r,self.probs=runtime,probs;self.calls=0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if func is not torch.ops.aten.div_.Tensor or not args or args[0] is not self.probs:
            return func(*args,**kwargs)
        q=args[1];r=self.r
        if q.dtype!=torch.float32 or q.shape!=self.probs.shape or q.ndim!=2 or not q.is_contiguous():
            r.failure=r.failure or 'B3_SAMPLER_NOISE_SHAPE_CHANGED'
            r.counts[0,2].add_(1)
            return func(*args,**kwargs)
        with _disable_current_modes():
            changed=q.clone();changed[:,1::2]*=65536
            events=[]
            if getattr(r,'acceptance_trace',None) is not None:
                from .quant_trace import prepare
                oracle=q.detach().cpu().clone();oracle[:,1::2]*=65536
                try:events=prepare(r,r.targets[0],[('noise',q,changed,oracle)])
                except ValueError as error:
                    r.failure=r.failure or str(error);r.counts[0,2].add_(1)
                    return func(*args,**kwargs)
        from .effect_changes import observe
        observe(r,r.targets[0] if getattr(r,'effect_changes',None) is not None else '@sampling',q,changed,'noise_operand')
        output=func(self.probs,changed,*args[2:],**kwargs)
        with _disable_current_modes():
            if events:
                from .quant_trace import consumed
                consumed(r,events,func._schema.name)
            r.counts[0,0].add_(1);r.counts[0,1].add_(1)
        self.calls+=1
        return output


def install(runtime):
    name='b3.row24.sampling_noise_bias'
    if name not in runtime.target_cache:return
    module=validate(runtime);original=module.random_sample
    def sample(probs,generators):
        r=runtime
        if r.owner is None or r.recipe['kind']!='sampling':return original(probs,generators)
        mode=NoiseMode(r,probs)
        with mode:result=original(probs,generators)
        if mode.calls!=1:
            r.failure=r.failure or 'B3_REAL_EXPONENTIAL_NOISE_CONSUMER_MISSING'
            r.counts[0,2].add_(1)
        return result
    if module.random_sample is not original:raise ValueError('B3_SAMPLER_BINDING_CHANGED')
    module.random_sample=sample
    runtime.global_bindings.append((module,'random_sample',sample))
