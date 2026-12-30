"""Streaming projection writes with native reload and rank-local byte witnesses."""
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


def reader_hash(reader):
    h=sha256()
    for part in reader.chunks(block_bytes=65536):
        h.update(part)
    return h.hexdigest()


def stream_hash(t):
    if t.device.type=='npu' and t.dtype==torch.int8:
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageReader
        reader=PhysicalStorageReader(t,maximum_bytes=t.numel())
        return reader_hash(reader)
    return _digest(t)


def before_fields(target, spec, site):
    # Do this only on targeted inspection and admission, never on list.
    mode=spec.mode
    if mode=='expert_code_lsb':
        from .expert_codes import ExpertCodes
        return [ExpertCodes.operands(target)['sha256']]
    if mode not in ('weight','weight_scale','vocabulary_int8'):
        return None
    items=getattr(target,'items',None)
    modules=[m for _,m in items] if isinstance(items,tuple) else [target]
    if mode=='vocabulary_int8':
        from ..service_vocabulary_ops import row_digest
        head,=modules
        s=head.shard_indices
        rows=[t-s.org_vocab_start_index for t in site['dispatch']['tokens']
              if s.org_vocab_start_index<=t<s.org_vocab_end_index]
        return [row_digest(head.weight,rows)] if rows else []
    from .a5_projection import StreamLease,floating
    from ..service_projection import Projection
    spec=Projection(spec.mode,spec.gain)
    hashes=[]
    for module in modules:
        lease=(StreamLease if floating(module) else PersistentOperands)(module,spec)
        hashes.extend(stream_hash(t) for t in lease.operands().values())
    return hashes


def installed_before(lease):
    if hasattr(lease,'leases'):
        return [digest for part in lease.leases.values() for digest in part.initial]
    if hasattr(lease,'profile'):
        return [lease.profile['source']] if lease.owner else []
    return lease.initial if hasattr(lease,'initial') else [lease.before]


class RestartOperands(PersistentOperands):
    """Stream in place. Only a verified native reload can release a written target."""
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
        require(policy['recovery']=='NATIVE_RELOAD','PERSISTENT_POLICY')
        self.identities = [_key(t) for t in self.operands().values()]
        # This is an alias to the actual live buffer, never a saved value.
        # layerwise reload restores registered parameters but Ascend's
        # post-load hook may replace this unregistered derived tensor.
        self.derived = getattr(module,'weight_scale_fp32',None)
        if self.derived is not None:
            self.derived_key = _key(self.derived)
            self.derived_digest = _digest(self.derived)
        self.reader = None
        self.started = False

    def rebind_derived(self):
        dst=self.derived
        if dst is None:
            return 0
        src=self.module.weight_scale_fp32
        if src is dst:
            return 0
        base=self.module.weight_scale
        require(_key(dst)==self.derived_key and src.dtype==dst.dtype==torch.float32
                and src.shape==dst.shape==base.shape and src.device==dst.device==base.device
                and src.is_contiguous() and not src.requires_grad
                and _digest(src)==self.derived_digest, 'RELOAD_DERIVED_BYTES')
        if self.mode=='weight_scale':
            require(_key(base)==self.identities[0] and _digest(base)==self.initial[0],
                    'RELOAD_PRIMARY_BYTES')
        for current,loaded in zip(base.detach().view(-1).split(16384),_blocks(src),strict=True):
            require(torch.equal(current.float(),loaded),'RELOAD_DERIVED_VALUE')
        # Do not copy a saved weight. Only freshly reloaded data that passed
        # both the pre-write hash and the derivation check can reach the old address.
        for target,loaded in zip(_blocks(dst),_blocks(src),strict=True):
            target.copy_(loaded)
        require(_digest(dst)==self.derived_digest,'RELOAD_DERIVED_COPY')
        self.module.weight_scale_fp32=dst
        return 1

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
            require(reader.format in (2,29) and reader_hash(reader) == proof.before, 'QMM_WEIGHT_BEFORE')
            start = 0
            for part in reader.chunks(block_bytes=65536):
                self.check_owner()
                dst = weight.data_ptr() + start
                payload = ctypes.create_string_buffer(part.translate(table))
                self.started = True
                require(reader.copy(dst, len(part), payload, len(part), 1) == 0, 'QMM_WEIGHT_WRITE')
                start += len(part)
            require(start == size, 'QMM_CODE_TRUNCATED')
        self.initial = [proof.before]
        self.sealed.append(proof.target)
        self.changed.append(proof.changed)

    def _scales(self):
        self.initial = [_digest(t) for t in self.operands().values()]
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
        actual = ([reader_hash(self.reader)] if self.reader is not None else
                  [_digest(t) for t in self.operands().values()])
        require(self.sealed == actual, 'QMM_PERSISTENT_DRIFT')

    def reloaded(self):
        self.check_owner()
        return checked_fields(self.operands(), self.initial, self.reader)

    def restore(self):
        raise RuntimeError('RESTART_REQUIRED')


def checked_fields(fields, initial, reader=None):
    result = []
    for (key,t), old in zip(fields.items(),initial,strict=True):
        actual = reader_hash(reader) if reader is not None else _digest(t)
        require(actual==old,'NATIVE_RELOAD_BYTES')
        result.append(dict(field=key,bytes=t.numel()*t.element_size(),
                           before_sha256=old,restored_sha256=actual))
    return result


def recover(binding, lease, final, key, stage):
    """Worker-owned native reload while all schedulers are paused. Never retry."""
    worker = binding.reload_worker
    report = dict(method='reload_weights', snapshot_bytes=0, attempted=False, verified=False)
    final['reload'] = report
    try:
        require(stage=='applied' and worker.model_runner is binding.runner, 'RELOAD_OWNER')
        report['before']=installed_before(lease)
        require(binding.matches() is False and not binding.live.pins, 'RELOAD_ACTIVE')
        require(getattr(binding,'reload_key',None)!=key, 'RELOAD_DUPLICATE')
        binding.reload_key=key
        from vllm.config import set_current_vllm_config
        cfg=worker.model_runner.vllm_config
        require(worker.vllm_config is cfg,'RELOAD_CONFIG_OWNER')
        with set_current_vllm_config(cfg):
            report['attempted']=True
            worker.reload_weights()
        import torch
        if hasattr(torch,'npu'):
            torch.npu.synchronize()
        parts=lease.leases.values() if hasattr(lease,'leases') else (lease,)
        report['rebound_fp32']=sum(s.rebind_derived() for s in parts if isinstance(s,RestartOperands))
        require(binding.owns_target(worker.model_runner),'RELOAD_TARGET')
        final['physical_recovery']=lease.reloaded()
        require(binding._snapshot(binding.target)==binding.before,'RELOAD_LAYOUT')
        report['verified']=True
        return True
    except Exception as exc:
        worker._dcat_restart_required=True
        report['reason']=type(exc).__name__+':'+str(exc)[:160]
        return False
