"""Full hidden/logits baseline, repeat and clean-request restoration checks."""
import hashlib
from .records import canonical


def review_recovery(record):
    issues=[];proof=[]
    if 'service_baseline' in record:
        from .service_baseline import expand
        try:record=expand(record)
        except ValueError as error:return dict(status='NOT_PASSED',issues=[str(error)],ranks=[])
    phases_required=['repeat1','off','health']
    if record.get('mechanism')=='quant.batch_shared_scale':phases_required.insert(1,'repeat2')
    for w in record.get('workers',[]):
        phases={p['phase']:p for p in w.get('phases',[])}
        if len(phases)!=len(w.get('phases',[])) or not {'baseline',*phases_required}<=phases.keys():
            issues.append('FULL_BASELINE_REPEAT_RECOVERY_PHASES_REQUIRED');continue
        base=phases['baseline'];base_rows=base.get('logits',[])
        key=lambda r:(r['logical_request'],r['position'])
        bm={key(r):r for r in base_rows}
        if len(bm)!=len(base_rows) or not bm:issues.append('RECOVERY_BASELINE_POSITION_JOIN_INVALID')
        fault_keys={key(r) for r in phases.get('fault',{}).get('logits',[])}
        if set(bm)!=fault_keys:issues.append('RECOVERY_FAULT_BASELINE_POSITION_SET_DIFFERS')
        def finite(c):return isinstance(c,dict) and all(c.get(k)==0 for k in ('nan','posinf','neginf')) and c.get('elements',0)>0
        if any(not r.get('sha256') or not finite(r.get('nonfinite')) for r in base_rows):
            issues.append('RECOVERY_BASELINE_NONFINITE_OR_MISSING')
        def hidden(phase):
            rows=phase.get('hidden_calls',[])
            if not rows or any(not c.get('requests') or not c.get('tensors') or any(not t.get('sha256') or not finite(t.get('nonfinite')) for t in c['tensors']) for c in rows):
                issues.append('RECOVERY_FULL_HIDDEN_MISSING_OR_NONFINITE')
            if {(r['logical_request'],r['generation_position']) for c in rows for r in c.get('requests',[])}!=set(bm):
                issues.append('RECOVERY_HIDDEN_POSITION_JOIN_INCOMPLETE')
            from .hidden_rows import normalized
            try:return normalized(rows)
            except (ValueError,KeyError,TypeError) as error:
                issues.append('RECOVERY_HIDDEN_SLICE_INVALID:'+str(error));return []
        bh=hidden(base);hsha=hashlib.sha256(canonical(bh)).hexdigest()
        for name in phases_required:
            p=phases[name];rows=p.get('logits',[])
            if len(rows)!=len(bm) or {key(r) for r in rows}!=set(bm):
                issues.append('RECOVERY_POSITION_JOIN_INCOMPLETE:'+name)
            for r in rows:
                b=bm.get(key(r),{});s=r.get('statistics',{})
                if (not b or r.get('prefix_sha256')!=b.get('prefix_sha256')
                        or r.get('image_identifiers',[])!=b.get('image_identifiers',[])
                        or s.get('same_prefix') is not True or not finite(s.get('fault_nonfinite'))
                        or s.get('base_sha256')!=b.get('sha256') or s.get('fault_sha256')!=b.get('sha256')):
                    issues.append('FULL_LOGITS_NOT_BITWISE_RESTORED:'+name)
            if canonical(hidden(p))!=canonical(bh):issues.append('FULL_HIDDEN_NOT_BITWISE_RESTORED:'+name)
        proof.append(dict(rank=w.get('rank'),positions=len(bm),phases=phases_required,
            baseline_hidden_sha256=hsha,
            baseline_logits_sha256=hashlib.sha256(canonical([dict(logical_request=k[0],position=k[1],sha256=bm[k].get('sha256')) for k in sorted(bm)])).hexdigest(),
            comparison='FULL_BYTES_SHA256_NO_TOLERANCE'))
    return dict(status='NOT_PASSED' if issues else 'PASSED',issues=sorted(set(issues)),ranks=proof)
