"""Exercise the unchanged Native ABI on private buffers of an observed layout.

This is a bootstrap ABI test, not proof that a model consumed a fault. Binding
also requires an actual model reader; qualification requires real inject/clean.
"""
import hashlib
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .foundation_binding import require
from .native import owned_copy, complete_copy


def digest(value):
    with _disable_current_modes():
        host=value.detach().cpu().contiguous()
        return hashlib.sha256(host.view(torch.uint8).numpy().tobytes()).hexdigest()


def layout(value):
    require(isinstance(value,torch.Tensor) and value.dtype==torch.bfloat16
        and value.numel()>0 and value.is_contiguous() and not value.requires_grad,
        'NATIVE_PROBE_CONTIGUOUS_BF16_REQUIRED')
    return dict(shape=list(value.shape),stride=list(value.stride()),dtype=str(value.dtype),
        device=str(value.device),bytes=value.numel()*value.element_size())


def private_roundtrip(value,native):
    """Caller supplies a fresh, trusted NativeRegions object, never an address."""
    require(native.count()==0,'NATIVE_PROBE_FRESH_ABI_REQUIRED')
    with _disable_current_modes():
        geometry=layout(value)
        # Apply the same budget before allocating any private buffers or lease.
        chunks=(geometry['bytes']+(1<<20)-1)//(1<<20)
        require(chunks*2<=256 and geometry['bytes']*2<=64<<20,'NATIVE_PROBE_BUDGET')
        original=digest(value)
        target=value.detach().clone()
        source=torch.full_like(target,0.5)
        if digest(source)==original:source.fill_(-0.5)
        require(len({x.untyped_storage()._cdata for x in (value,target,source)})==3,
            'NATIVE_PROBE_PRIVATE_STORAGE_REQUIRED')
        expected=digest(source)
        require(expected!=original,'NATIVE_PROBE_CHANGE_REQUIRED')
        pairs=owned_copy(native,target,source)
        require(digest(target)==expected,'NATIVE_PROBE_COPY_BYTES')
        # A genuine device read is enqueued on the same stream. The existing
        # consumed() records and synchronizes its event before restoring.
        read=target.clone()
        require(digest(read)==expected,'NATIVE_PROBE_PRIVATE_READER')
        complete_copy(native,pairs)
        restored=digest(target)
        require(restored==original and digest(source)==expected,'NATIVE_PROBE_RESTORE_BYTES')
        require(native.count()==0,'NATIVE_PROBE_LEASES_REMAIN')
        require(layout(value)==geometry and digest(value)==original,'NATIVE_PROBE_MODEL_CHANGED')
    return dict(status='PRIVATE_NATIVE_ROUNDTRIP_PASSED',layout=geometry,chunks=chunks,
        original_sha256=original,changed_sha256=expected,restored_sha256=restored,
        original_bytes_unchanged=True,native_regions=0,model_consumer_tested=False,
        live_fault_recovery_tested=False,binding_granted=False,qualification_granted=False)
