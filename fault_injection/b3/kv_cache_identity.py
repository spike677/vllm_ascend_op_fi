"""Live cache allocation/layout identity, excluding legitimate byte versions."""
import torch
from .foundation_binding import require


def describe(tensor):
    require(isinstance(tensor,torch.Tensor) and tensor.dtype==torch.bfloat16
        and tensor.ndim==4 and tensor.is_contiguous(),'KV_CACHE_IDENTITY_LAYOUT')
    if tensor.device.type=='npu':
        import torch_npu
        require(int(torch_npu.get_npu_format(tensor))==2,'KV_CACHE_IDENTITY_ND_REQUIRED')
    storage=tensor.untyped_storage()
    return (storage._cdata,storage.data_ptr(),storage.nbytes(),tensor.data_ptr(),tensor.storage_offset(),
        tuple(tensor.shape),tuple(tensor.stride()),str(tensor.dtype),str(tensor.device))


def remember(impl):
    return [(getattr(impl,n),describe(getattr(impl,n))) for n in ('key_cache','value_cache')]


def check(impl,observed):
    require(len(observed)==2,'KV_CACHE_IDENTITY_PAIR')
    for name,(original,identity) in zip(('key_cache','value_cache'),observed):
        require(getattr(impl,name) is original and describe(original)==identity,'KV_CACHE_ALLOCATION_OR_LAYOUT_CHANGED')
