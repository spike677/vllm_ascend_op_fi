"""Exercise existing snapshot ABI on a private buffer with the live layout.

Original model bytes are read and checked, never written by this probe.
This bootstrap proof is not fault recovery: the subsequent real inject/clean
test must also retain the standard live-parameter restoration receipts.
"""
import torch
from .foundation_binding import require
from .storage import Snapshot, DenseRegionSnapshot, SlotLedger


def layout(tensor):
    require(not tensor.requires_grad and tensor.numel()>0,'PARAMETER_OWNED_NONEMPTY_REQUIRED')
    if tensor.device.type=='npu':
        import torch_npu
        fmt=int(torch_npu.get_npu_format(tensor))
        physical=int(torch_npu.get_storage_size(tensor))*tensor.element_size()
    else:
        require(tensor.device.type=='cpu','PARAMETER_DEVICE_UNREVIEWED')
        fmt=2;physical=tensor.untyped_storage().nbytes()
    return dict(shape=list(tensor.shape),stride=list(tensor.stride()),dtype=str(tensor.dtype),
        offset=tensor.storage_offset(),format=fmt,logical_bytes=tensor.numel()*tensor.element_size(),
        allocation_bytes=physical,device=str(tensor.device))


def private_roundtrip(tensor, *, dense, budget):
    before_layout=layout(tensor);before_identity=SlotLedger.identity(tensor)
    cls=DenseRegionSnapshot if dense else Snapshot
    original=cls(tensor,budget)
    private=tensor.detach().clone()
    if tensor.device.type=='npu':
        import torch_npu
        if int(torch_npu.get_npu_format(private))!=before_layout['format']:
            private=torch_npu.npu_format_cast(private,before_layout['format'])
    require(private.untyped_storage().data_ptr()!=tensor.untyped_storage().data_ptr(),'PARAMETER_PROBE_MUST_BE_PRIVATE')
    private_layout=layout(private)
    require(all(private_layout[k]==before_layout[k] for k in ('shape','stride','dtype','format','logical_bytes')),
            'PARAMETER_PRIVATE_LAYOUT_MISMATCH')
    if not dense:require(private_layout['allocation_bytes']==before_layout['allocation_bytes'],'PARAMETER_PRIVATE_ALLOCATION_SIZE')
    snapshot=cls(private,budget)
    private.zero_()
    if snapshot.digest()==snapshot.before_sha256:private.fill_(1)
    changed=snapshot.digest()
    require(changed!=snapshot.before_sha256,'PARAMETER_PRIVATE_MUTATION_UNPROVEN')
    proof=snapshot.restore()
    require(proof['before_sha256']==proof['restored_sha256'],'PARAMETER_PRIVATE_RESTORE_FAILED')
    require(SlotLedger.identity(tensor)==before_identity and layout(tensor)==before_layout and
            original.digest()==original.before_sha256,'PARAMETER_ORIGINAL_CHANGED_BY_PROBE')
    return dict(status='PRIVATE_ROUNDTRIP_PASSED',live_layout=before_layout,
        original_sha256=original.before_sha256,original_bytes_unchanged=True,private_changed_sha256=changed,
        private_recovery=proof,includes_padding=not dense,snapshot_class=cls.__name__,
        live_parameter_mutation_recovery_tested=False,qualification_granted=False)
