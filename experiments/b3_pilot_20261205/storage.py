"""Control-boundary snapshots of owned live allocations, including NZ padding.

Only used while the dedicated pilot API is drained and its scheduler paused.
No restoration from a caller-provided address, shape, byte string or old owner.
"""
import ctypes
import hashlib


class Snapshot:
    def __init__(self, tensor, budget):
        import torch
        self.tensor = tensor
        self.storage = tensor.untyped_storage()
        self.identity = self._identity()
        self.cpu = tensor.device.type == 'cpu'
        if self.cpu:
            self.size = tensor.numel() * tensor.element_size()
            if self.size > budget:
                raise ValueError('B3_SNAPSHOT_BUDGET')
            self.saved = tensor.clone()
        else:
            from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageWitness
            self.witness = PhysicalStorageWitness(tensor, maximum_bytes=budget)
            self.size = self.witness.size
            self.saved = self.witness.before
        self.before_sha256 = self.digest()

    def _identity(self):
        t = self.tensor
        return (id(t), t.device, t.dtype, t.data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()))

    def check(self):
        if self._identity() != self.identity or self.tensor.untyped_storage().data_ptr() != self.storage.data_ptr():
            raise RuntimeError('B3_STORAGE_IDENTITY_CHANGED')

    def digest(self):
        self.check()
        if self.cpu:
            raw = self.tensor.detach().contiguous().view(__import__('torch').uint8).numpy().tobytes()
        else:
            raw = self.witness.read()
        return hashlib.sha256(raw).hexdigest()

    def restore(self):
        self.check()
        if self.cpu:
            self.tensor.copy_(self.saved)
        else:
            # read() revalidates allocation length, format and owning stream.
            self.witness.read()
            data = ctypes.create_string_buffer(self.saved)
            code = self.witness.copy(self.storage.data_ptr(), self.size, data, self.size, 1)
            if code:
                raise RuntimeError('B3_RESTORE_COPY_FAILED:' + str(code))
            self.witness.stream.synchronize()
        after = self.digest()
        if after != self.before_sha256:
            raise RuntimeError('B3_STORAGE_BYTES_NOT_RESTORED')
        return dict(bytes=self.size, before_sha256=self.before_sha256, restored_sha256=after)
