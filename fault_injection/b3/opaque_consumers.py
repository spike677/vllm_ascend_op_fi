"""Observe a source-pinned Triton GDN reader invisible to Torch dispatch."""
import functools
import inspect
from .stack import SOURCES, source_matches
import torch
from torch.utils._python_dispatch import _disable_current_modes

DEVICE_SHA=SOURCES['gdn.device']
GATING_SHA=SOURCES['gdn.kernel']
READER='vllm_ascend.ops.triton.fused_gdn_gating.fused_gdn_gating_patch'


def observe(runtime,original,arguments,call):
    touched={t.untyped_storage().data_ptr():runtime.pending[t.untyped_storage().data_ptr()][0]
             for t in arguments if isinstance(t,torch.Tensor) and t.untyped_storage().data_ptr() in runtime.pending}
    result=call()  # Exactly once. A failure must not become a consumer receipt.
    with _disable_current_modes():
        for pointer,index in touched.items():
            from .consumer_aliases import consumed
            consumed(runtime,pointer,READER)
        if touched and runtime.measurement:
            runtime.consumer_operations.append(dict(operator=READER,sites=[runtime.targets[i] for i in touched.values()],
                copy=False,numeric_consumer=True,aliased_return=False,source_sha256=getattr(runtime,"gdn_kernel_sha256",None)))
            runtime.consumer_operations=runtime.consumer_operations[-64:]
    return result


def validate_signature(original):
    params=inspect.signature(original).parameters
    names=list(params)
    if names not in (['A_log','a','b','dt_bias'],['A_log','a','b','dt_bias','output_head_major','output_raw_beta']):
        raise ValueError('B3_GDN_GATING_SIGNATURE_CHANGED')
    if any(p.kind!=inspect.Parameter.POSITIONAL_OR_KEYWORD for p in params.values()):
        raise ValueError('B3_GDN_GATING_SIGNATURE_CHANGED')
    for name in names[4:]:
        if params[name].default is not False or params[name].annotation not in (bool,'bool'):
            raise ValueError('B3_GDN_GATING_DEFAULT_CHANGED')
    return inspect.signature(original)


def reject_consumption(r,arguments,flags):
    from .consumer_aliases import origins
    from .execution_policy import event
    roots=origins(r)
    touched={t.untyped_storage().data_ptr() for t in arguments if isinstance(t,torch.Tensor)} & set(r.pending)
    selected={roots.get(p,p) for p in touched}
    event(r,'GDN_CONSUMER_UNPROVEN',flags=flags,affected_sites=[r.targets[r.pending[p][0]] for p in touched])
    if not touched:return
    from .daily_recovery import unproven
    if not unproven(r,'B3_GDN_NONDEFAULT_CONSUMER_UNPROVEN',flags=flags):
        r.failure=r.failure or 'B3_GDN_NONDEFAULT_CONSUMER_UNPROVEN'
    for root in selected:
        aliases=[p for p in r.pending if roots.get(p,p)==root]
        index=r.pending[aliases[0]][0];r.counts[index,2].add_(1)
        for p in aliases:
            r.pending.pop(p);roots.pop(p,None)
            trace=getattr(r,'trace_pending',{}).pop(p,None)
            if trace and getattr(r,'acceptance_trace',None):r.acceptance_trace.fail(trace[0],r.failure)


def validated_reader(runtime):
    if runtime.model_device.type!='npu':return
    from vllm_ascend.device.device_op import DeviceOperator,fused_gdn_gating_patch
    descriptor=inspect.getattr_static(DeviceOperator,'fused_gdn_gating')
    if not isinstance(descriptor,staticmethod):raise ValueError('B3_GDN_GATING_STATIC_BINDING_CHANGED')
    original=descriptor.__func__
    if (not source_matches(runtime,'gdn.device',inspect.getsourcefile(original)) or
            not source_matches(runtime,'gdn.kernel',inspect.getsourcefile(fused_gdn_gating_patch)) or
            validate_signature(original) is None):
        raise ValueError('B3_GDN_GATING_SOURCE_CHANGED')
    runtime.gdn_kernel_sha256=runtime._source_sha(inspect.getsourcefile(fused_gdn_gating_patch))
    return DeviceOperator,original


def install(runtime):
    validated=validated_reader(runtime)
    if validated is None:return
    DeviceOperator,original=validated
    signature=inspect.signature(original)
    @functools.wraps(original)
    def wrapper(*args,**kwargs):
        binding=signature.bind(*args,**kwargs);binding.apply_defaults();bound=binding.arguments
        flags={name:bound.get(name,False) for name in ('output_head_major','output_raw_beta')}
        if any(value is not False for value in flags.values()):
            reject_consumption(runtime,(bound['a'],bound['b']),{k:repr(v) for k,v in flags.items()})
            return original(*args,**kwargs)
        if runtime.owner is None or getattr(runtime,'daily_suspended',False) or not runtime.pending:return original(*args,**kwargs)
        return observe(runtime,original,(bound['a'],bound['b']),lambda:original(*args,**kwargs))
    setattr(DeviceOperator,'fused_gdn_gating',staticmethod(wrapper))
    runtime.global_bindings.append((DeviceOperator,'fused_gdn_gating',wrapper))
