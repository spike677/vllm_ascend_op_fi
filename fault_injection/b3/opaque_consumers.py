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
                copy=False,numeric_consumer=True,aliased_return=False,source_sha256=GATING_SHA))
            runtime.consumer_operations=runtime.consumer_operations[-64:]
    return result


def validated_reader(runtime):
    if runtime.model_device.type!='npu':return
    from vllm_ascend.device.device_op import DeviceOperator,fused_gdn_gating_patch
    descriptor=inspect.getattr_static(DeviceOperator,'fused_gdn_gating')
    if not isinstance(descriptor,staticmethod):raise ValueError('B3_GDN_GATING_STATIC_BINDING_CHANGED')
    original=descriptor.__func__
    if (not source_matches(runtime,'gdn.device',inspect.getsourcefile(original)) or
            not source_matches(runtime,'gdn.kernel',inspect.getsourcefile(fused_gdn_gating_patch)) or
            list(inspect.signature(original).parameters)!=['A_log','a','b','dt_bias']):
        raise ValueError('B3_GDN_GATING_SOURCE_CHANGED')
    return DeviceOperator,original


def install(runtime):
    validated=validated_reader(runtime)
    if validated is None:return
    DeviceOperator,original=validated
    signature=inspect.signature(original)
    @functools.wraps(original)
    def wrapper(*args,**kwargs):
        if runtime.owner is None or not runtime.pending:return original(*args,**kwargs)
        bound=signature.bind(*args,**kwargs).arguments
        return observe(runtime,original,(bound['a'],bound['b']),lambda:original(*args,**kwargs))
    setattr(DeviceOperator,'fused_gdn_gating',staticmethod(wrapper))
    runtime.global_bindings.append((DeviceOperator,'fused_gdn_gating',wrapper))
