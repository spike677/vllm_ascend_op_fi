"""Acceptance-only proof of the unused FP32 mirror; never claims a reader."""
from .acceptance_trace import tensor_record


def same(left,right):
    return all(left[k]==right[k] for k in ('shape','dtype','logical_bytes','logical_sha256'))


def prepare_auxiliary(original,replacement,reference):
    before,after,oracle=map(tensor_record,(original,replacement,reference))
    if not same(after,oracle):raise ValueError('B3_SCALE_MIRROR_REFERENCE_MISMATCH')
    return dict(role='weight_scale_fp32',consumer_required=False,consumed=False,
                reason='PINNED_NONCHUNKED_W8A8_READS_PRIMARY_SCALE',
                original=before,replacement=after,reference=oracle,applied=False,restored=False)


def applied_auxiliary(row,target):
    if row['applied']:raise ValueError('B3_SCALE_MIRROR_APPLY_ORDER')
    row['actual_write']=tensor_record(target)
    if not same(row['actual_write'],row['reference']):raise ValueError('B3_SCALE_MIRROR_WRITE_MISMATCH')
    row['applied']=True


def restored_auxiliary(row,target):
    if not row['applied']:raise ValueError('B3_SCALE_MIRROR_WRITE_UNPROVEN')
    row['recovery']=dict(boundary='STANDARD_SNAPSHOT_RESTORE_AFTER_DRAIN',**tensor_record(target))
    if not same(row['recovery'],row['original']):raise ValueError('B3_SCALE_MIRROR_RESTORE_MISMATCH')
    row['restored']=True
