"""Read-only ACL witness for the entire live allocation, including NZ padding.

No raw addresses are accepted from a caller. This helper cannot write memory.
The existing persistent region leases remain responsible for ownership/recovery.
"""
import ctypes,hashlib
from fault_injection.engines.region_lease import identity


class PhysicalStorageWitness:
    def __init__(self,tensor,*,maximum_bytes):
        import torch_npu,torch
        if tensor.device.type!='npu' or tensor.storage_offset()!=0 or tensor.requires_grad:
            raise ValueError('PHYSICAL_WITNESS_LIVE_BASE_NPU_REQUIRED')
        size=int(torch_npu.get_storage_size(tensor))*tensor.element_size()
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
        if int(torch_npu.get_storage_size(self.tensor))*self.tensor.element_size()!=self.size:
            raise RuntimeError('PHYSICAL_WITNESS_SIZE_CHANGED')
        self.stream.synchronize();buffer=ctypes.create_string_buffer(self.size)
        # ACL_MEMCPY_DEVICE_TO_HOST=2; the public operator supplied the physical
        # allocation length. Never infer it from shape/stride or read neighbors.
        code=self.copy(buffer,self.size,self.storage.data_ptr(),self.size,2)
        if code:raise RuntimeError('PHYSICAL_WITNESS_COPY_FAILED:'+str(code))
        return buffer.raw

    def restored(self):
        raw=self.read()
        if raw!=self.before:raise RuntimeError('PHYSICAL_STORAGE_BYTES_NOT_RESTORED')
        return dict(bytes=self.size,format=self.format,before_sha256=self.before_sha256,
            restored_sha256=hashlib.sha256(raw).hexdigest(),includes_padding=True)
