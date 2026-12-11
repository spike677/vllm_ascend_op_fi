"""Native V-tail requires the actual paged FIA branch, not PA."""
from .paged_kv_protocol import check as check_paged
from .unreviewed_path import UnreviewedPath


def check(registry,decoder):
    check_paged(registry,decoder)
    for layer in decoder.layers:
        impl=layer.self_attn.attn.impl
        head=getattr(impl,'head_size',None)
        if type(head) is not int or head<32 or head==512:
            raise UnreviewedPath('M2_NATIVE_VTAIL_HEAD_GEOMETRY_UNREVIEWED')
        compilation=getattr(impl.vllm_config,'compilation_config',None)
        mode=getattr(compilation,'cudagraph_mode',None)
        if mode is None or getattr(mode,'name',None)!='NONE':
            raise UnreviewedPath('M2_NATIVE_VTAIL_EAGER_FIA_REQUIRED')
    from .native import configuration
    configuration()  # Exact trusted file SHA; ABI and real leases still checked on arm.
