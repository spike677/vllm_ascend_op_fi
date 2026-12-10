"""All-participant diagnostics; partial success never grants group recovery."""
from collections import Counter


def summarize(rows,members,*,phase):
    expected=list(members)
    counts=Counter(r.get('rank') for r in rows if isinstance(r,dict)) if isinstance(rows,list) else Counter()
    missing=[r for r in expected if counts[r]==0]
    duplicate=[r for r,n in counts.items() if n>1]
    unexpected=[r for r in counts if r not in expected]
    failed=[];enabled=[];pending=[];details=[]
    for row in rows if isinstance(rows,list) else []:
        if not isinstance(row,dict):continue
        rank=row.get('rank');value=row.get('value') or {}
        audit=value.get('audit',value) if isinstance(value,dict) else {}
        if row.get('ok') is not True or audit.get('recovery_required') is True:failed.append(rank)
        if audit.get('owner') is not None:enabled.append(rank)
        if any(type(audit.get(k)) is int and audit[k]>0 for k in ('pending','kv_leases','snapshots','native_regions','hccl_state','hccl_buffer_bytes')):
            pending.append(rank)
        details.append(dict(rank=rank,ok=row.get('ok') is True,code=row.get('code'),
            owner=audit.get('owner'),recovery_required=audit.get('recovery_required')))
    return dict(phase=phase,expected_workers=expected,missing_workers=missing,
        duplicate_workers=duplicate,unexpected_workers=unexpected,failed_workers=failed,
        still_enabled_workers=enabled,pending_cleanup_workers=pending,workers=details,
        complete=not(missing or duplicate or unexpected or failed),
        recovery_proven=False)
