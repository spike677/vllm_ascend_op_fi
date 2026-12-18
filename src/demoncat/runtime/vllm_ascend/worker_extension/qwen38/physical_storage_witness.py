"""Read-only ACL witness for the entire live allocation, including NZ padding.

No raw addresses are accepted from a caller. This helper cannot write memory.
The existing persistent region leases remain responsible for ownership/recovery.
"""
import ctypes,hashlib
from fault_injection.engines.region_lease import identity


def checked_extent(*, units, element_size, count, backing, packed_nz_int32=False):
    """Resolve units before any transfer. The owning storage is an upper bound.

    The audited W4A8 expert path casts INT8 to NZ and then views it as INT32.
    Some descriptors keep the original byte-element count. Only an explicitly
    identified, unpadded packing with both independent lengths can use it.
    """
    if not all(type(v) is int and v > 0 for v in (units,element_size,count,backing)):
        raise ValueError('PHYSICAL_WITNESS_LENGTH')
    logical=count*element_size
    if packed_nz_int32:
        if element_size!=4 or backing!=logical or units not in (count,backing):
            raise ValueError('PHYSICAL_WITNESS_PACKED_EXTENT')
        return backing
    size=units*element_size
    if not logical<=size<=backing:
        raise ValueError('PHYSICAL_WITNESS_STORAGE_BOUND')
    return size


def _extent(tensor, packed):
    import torch,torch_npu
    if packed and (tensor.dtype!=torch.int32 or tensor.ndim!=3 or
                   int(torch_npu.get_npu_format(tensor))!=29):
        raise ValueError('PHYSICAL_WITNESS_PACKED_TYPE')
    return checked_extent(units=int(torch_npu.get_storage_size(tensor)),
                          element_size=tensor.element_size(),count=tensor.numel(),
                          backing=tensor.untyped_storage().nbytes(),packed_nz_int32=packed)


class PhysicalStorageWitness:
    def __init__(self,tensor,*,maximum_bytes,packed_nz_int32=False):
        import torch_npu,torch
        if tensor.device.type!='npu' or tensor.storage_offset()!=0 or tensor.requires_grad:
            raise ValueError('PHYSICAL_WITNESS_LIVE_BASE_NPU_REQUIRED')
        self.packed_nz_int32=packed_nz_int32
        size=_extent(tensor,packed_nz_int32)
        if not 0<size<=maximum_bytes or tensor.data_ptr()!=tensor.untyped_storage().data_ptr():
            raise ValueError('PHYSICAL_WITNESS_BASE_OR_BUDGET')
        self.tensor=tensor;self.storage=tensor.untyped_storage();self.identity=identity(tensor)
        self.format=int(torch_npu.get_npu_format(tensor));self.size=size
        self.stream=torch.npu.current_stream();self.lib=ctypes.CDLL('libascendcl.so')
        self.copy=self.lib.aclrtMemcpy
        self.copy.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
        self.copy.restype=ctypes.c_int
        self.before=self.read();self.before_sha256=hashlib.sha256(self.before).hexdigest()

    def read(self):
        import torch,torch_npu
        if identity(self.tensor)!=self.identity or int(torch_npu.get_npu_format(self.tensor))!=self.format or torch.npu.current_stream()!=self.stream:
            raise RuntimeError('PHYSICAL_WITNESS_OBJECT_OR_STREAM_CHANGED')
        if _extent(self.tensor,self.packed_nz_int32)!=self.size:
            raise RuntimeError('PHYSICAL_WITNESS_SIZE_CHANGED')
        self.stream.synchronize();buffer=ctypes.create_string_buffer(self.size)
        # ACL_MEMCPY_DEVICE_TO_HOST=2. Use only the previously verified storage range.
        code=self.copy(buffer,self.size,self.storage.data_ptr(),self.size,2)
        if code:raise RuntimeError('PHYSICAL_WITNESS_COPY_FAILED:'+str(code))
        return buffer.raw

    def restored(self):
        raw=self.read()
        if raw!=self.before:raise RuntimeError('PHYSICAL_STORAGE_BYTES_NOT_RESTORED')
        return dict(bytes=self.size,format=self.format,before_sha256=self.before_sha256,
            restored_sha256=hashlib.sha256(raw).hexdigest(),includes_padding=True)
