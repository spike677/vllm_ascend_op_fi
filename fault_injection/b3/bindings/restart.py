"""Terminal projection lease. Stream a whole proven allocation without an undo copy."""
from hashlib import sha256

import torch

from ..service_persistent_write import Offset, inspect_allocation, translate_codes
from ..service_projection import PersistentOperands, require
from ..primitives import expand_peak


def _key(t):
    return (id(t), t.device, t.dtype, t.data_ptr(), t.storage_offset(),
            t.untyped_storage().nbytes(), tuple(t.shape), tuple(t.stride()))


def _blocks(t):
    return t.detach().view(-1).split(65536 // t.element_size())


def _digest(t):
    h = sha256()
    for part in _blocks(t):
        h.update(part.view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


class RestartOperands(PersistentOperands):
    """The controller never releases traffic after a terminal stop or partial write."""
    terminal = True

    def __init__(self, module, spec, *, authorized, scope=None):
        from .single import budget
        super().__init__(module, spec)
        require(authorized is True,'RESTART_AUTHORIZATION_REQUIRED')
        if scope is None:
            policy = budget(module,self.mode)
        else:
            from .single import policy_for
            from .linear import operand_regions
            require(sum(m is module for _,m in scope)==1,'RESTART_SCOPE')
            policy = policy_for(self.mode,operand_regions(scope,self.mode))
        require(policy['recovery']=='RESTART_REQUIRED','RESTART_AUTHORIZATION_REQUIRED')
        self.identities = [_key(t) for t in self.operands().values()]
        self.reader = None
        self.started = False

    def check_owner(self):
        require(self.identities == [_key(t) for t in self.operands().values()], 'QMM_OWNER_CHANGED')

    def _codes(self, weight):
        offset = Offset(8, self.spec.gain)
        size = weight.numel()
        proof = inspect_allocation(weight, offset, maximum_bytes=size)
        require(proof.changed > 0, 'QMM_NO_CHANGE')
        table, _ = translate_codes(offset)
        self.check_owner()
        if weight.device.type == 'cpu':
            require(_digest(weight) == proof.before, 'QMM_WEIGHT_BEFORE')
            for part in _blocks(weight):
                raw = part.numpy().tobytes().translate(table)
                self.started = True
                part.copy_(torch.frombuffer(bytearray(raw), dtype=torch.int8))
        else:
            import ctypes
            from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageReader
            self.reader = reader = PhysicalStorageReader(weight, maximum_bytes=size)
            require(reader.format == 29 and reader.digest() == proof.before, 'QMM_WEIGHT_BEFORE')
            start = 0
            for part in reader.chunks(block_bytes=65536):
                self.check_owner()
                dst = weight.data_ptr() + start
                payload = ctypes.create_string_buffer(part.translate(table))
                self.started = True
                require(reader.copy(dst, len(part), payload, len(part), 1) == 0, 'QMM_WEIGHT_WRITE')
                start += len(part)
            require(start == size, 'QMM_CODE_TRUNCATED')
        self.sealed.append(proof.target)
        self.changed.append(proof.changed)

    def _scales(self):
        base = self.module.weight_scale
        values = [expand_peak(s.abs().amax().float(), gain=self.spec.gain, dtype=base.dtype)
                  for s in self.scale_regions(base)]
        require(all(bool(torch.isfinite(v) & (v > 0)) for v in values), 'QMM_SCALE_REPLACEMENT')
        for t in self.operands().values():
            self.check_owner()
            changed, target = 0, sha256()
            for region,value in zip(self.scale_regions(t),values,strict=True):
                for part in _blocks(region):
                    block = value.to(t).expand_as(part).contiguous()
                    changed += int((part != block).sum().item())
                    target.update(block.view(torch.uint8).cpu().numpy().tobytes())
                    self.started = True
                    part.copy_(block)
            require(changed, 'QMM_NO_CHANGE')
            self.sealed.append(target.hexdigest())
            self.changed.append(changed)

    def install(self):
        self.check_owner()
        require(not self.started, 'QMM_WRITE_STATE')
        if self.mode == 'weight':
            self._codes(self.module.weight)
        else:
            self._scales()
        self.verify()

    def verify(self):
        self.check_owner()
        actual = ([self.reader.digest()] if self.reader is not None else
                  [_digest(t) for t in self.operands().values()])
        require(self.sealed == actual, 'QMM_PERSISTENT_DRIFT')

    def restore(self):
        raise RuntimeError('RESTART_REQUIRED')
