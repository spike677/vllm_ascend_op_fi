"""Conservative full-fingerprint and actual-site comparison, no qualification grant."""
import hashlib
from .records import canonical


def process_keys(rows):
    if len(rows)!=2 or sorted(r.get('rank',-1) for r in rows)!=[0,1]:return None
    keys=[]
    for row in rows:
        value=row.get('process_start_identity','');parts=value.split(':')
        if (type(row.get('pid')) is not int or len(parts)!=4 or parts[0]!='proc'
                or not parts[1] or parts[2]!=str(row['pid']) or not parts[3].isdecimal()
                or not row.get('worker_start_identity')):return None
        keys.append(value)
    return keys if len(set(keys))==2 else None


def fingerprint(record):
    logits=[];hidden=[];hits=[];requests={};issues=[]
    workers=record.get('workers',[])
    if sorted(w.get('rank',-1) for w in workers)!=[0,1]:issues.append('EXACT_TP2_RANKS_REQUIRED')
    for worker in sorted(record['workers'],key=lambda w:w['rank']):
        rank=worker['rank'];phase=next(p for p in worker['phases'] if p['phase']=='fault')
        positions={}
        if not phase.get('hidden_calls'):issues.append('FULL_HIDDEN_CALL_JOIN_MISSING')
        hidden.extend(dict(rank=rank,**call) for call in phase.get('hidden_calls',[]))
        observations=phase.get('hit_observations',[])
        if not observations or any(o.get('status')!='ACTUAL_SITE_EVENTS' for o in observations):
            issues.append('ACTUAL_HIT_LOCATION_UNPROVEN')
        hits.extend(dict(rank=rank,**hit) for o in observations for hit in o.get('hits',[]))
        for row in phase['logits']:
            s=row['statistics'];key=(rank,row['logical_request'])
            positions.setdefault(row['logical_request'],[]).append(row['position'])
            requests[key]=requests.get(key,False) or s['base_sha256']!=s['fault_sha256'] or any(s['fault_nonfinite'][k] for k in ('nan','posinf','neginf'))
            logits.append(dict(rank=rank,logical_request=row['logical_request'],position=row['position'],sha256=s['fault_sha256']))
        if len(positions)!=8 or any(sorted(v)!=list(range(4)) for v in positions.values()):
            issues.append('EIGHT_REQUESTS_FOUR_POSITIONS_PER_RANK_REQUIRED')
        joined={(request['logical_request'],request['generation_position'])
                for observation in observations for hit in observation.get('hits',[]) for request in hit.get('requests',[])}
        expected={(logical,pos) for logical,values in positions.items() for pos in values}
        if not expected.issubset(joined):issues.append('HIT_REQUEST_POSITION_COVERAGE_INCOMPLETE')
        if worker.get('retained_tensor_bytes')!=0:issues.append('COLLECTOR_RESOURCES_NOT_ZERO')
    if not hits or any(not h['applied'] for h in hits):issues.append('ELIGIBLE_SITE_NOT_APPLIED')
    rows=[dict(rank=k[0],logical_request=k[1],effect_observed=v) for k,v in sorted(requests.items())]
    logits.sort(key=lambda r:(r['rank'],r['logical_request'],r['position']))
    return dict(logits_sha256=hashlib.sha256(canonical(logits)).hexdigest(),
        hidden_sha256=hashlib.sha256(canonical(hidden)).hexdigest(),
        hit_locations_sha256=hashlib.sha256(canonical(hits)).hexdigest(),
        hit_locations=hits,requests=rows,issues=sorted(set(issues)))


def review_three(records,*,documented_no_effect=None):
    issues=[];documented_no_effect=documented_no_effect or {}
    if len(records)!=3:return dict(status='NOT_PASSED',issues=['THREE_CYCLES_REQUIRED'],qualification_granted=False)
    owners=[r['owner'] for r in records]
    if not process_keys(records[0].get('worker_identity',[])) or any(r.get('worker_identity')!=records[0]['worker_identity'] for r in records):
        issues.append('SAME_WORKER_GROUP_UNPROVEN')
    if owners[0]==owners[1] or owners[1]!=owners[2]:issues.append('SECOND_OWNER_MUST_BE_REOPENED_IN_CYCLE_THREE')
    for key in ('mechanism','implementation_sha256','deployment_sha256'):
        if len({r[key] for r in records})!=1:issues.append('CYCLE_IDENTITY_MISMATCH:'+key)
    fingerprints=[fingerprint(r) for r in records]
    for f in fingerprints:issues.extend(f['issues'])
    for key in ('logits_sha256','hidden_sha256','hit_locations_sha256'):
        if len({f[key] for f in fingerprints})!=1:issues.append('CYCLE_FINGERPRINT_MISMATCH:'+key)
    for i,f in enumerate(fingerprints):
        if len({r['logical_request'] for r in f['requests']})!=8:issues.append('EIGHT_FIXED_REQUESTS_REQUIRED')
        for request in f['requests']:
            if not request['effect_observed']:
                reason=documented_no_effect.get(request['logical_request'])
                if not isinstance(reason,dict) or not reason.get('reason') or not reason.get('evidence_sha256'):
                    issues.append('REQUEST_WITHOUT_EFFECT_OR_EVIDENCE_REASON:'+str(i)+':'+request['logical_request'])
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),
        owners=owners,cycles=fingerprints,documented_no_effect=documented_no_effect,
        comparison='BITWISE_EXACT; differing B8 fingerprints require an independently measured noise-bound review',
        qualification_granted=False)


def review_processes(first,second):
    issues=[]
    a_ids=first.get('worker_identity',[]);b_ids=second.get('worker_identity',[])
    a_keys,b_keys=process_keys(a_ids),process_keys(b_ids)
    if not a_keys or not b_keys or set(a_keys)&set(b_keys):
        issues.append('NEW_WORKER_PROCESS_IDENTITY_UNPROVEN')
    for key in ('mechanism','implementation_sha256','deployment_sha256'):
        if first[key]!=second[key]:issues.append('CROSS_PROCESS_IDENTITY_MISMATCH:'+key)
    a,b=fingerprint(first),fingerprint(second);issues+=a['issues']+b['issues']
    for key in ('logits_sha256','hidden_sha256','hit_locations_sha256'):
        if a[key]!=b[key]:issues.append('CROSS_PROCESS_FINGERPRINT_MISMATCH:'+key)
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),qualification_granted=False)


def review_files(raw):
    import json
    from pathlib import Path
    scopes=raw.get('scopes',[])+([raw['reopen_scope']] if raw.get('reopen_scope') else [])
    records=[];issues=[]
    for scope in scopes:
        reference=scope.get('effect_raw',{});p=Path(reference.get('path',''))
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=reference.get('sha256'):
            issues.append('CYCLE_EFFECT_RAW_SHA_MISMATCH');continue
        record=json.loads(p.read_bytes());records.append(record)
        if record['owner']!=scope['owner']:issues.append('CYCLE_EFFECT_OWNER_MISMATCH')
        ranks=scope.get('evidence',{}).get('ranks',[])
        if ({r.get('rank') for r in ranks}!={0,1} or any(r.get('owner')!=scope['owner'] or
                any(r.get(k) is not True for k in ('consumer','bytes_restored','resources_zero','canary_exact')) for r in ranks)):
            issues.append('CYCLE_RECOVERY_OR_CONSUMER_UNPROVEN')
        if not scope.get('detached'):issues.append('CYCLE_DETACH_MISSING')
    result=review_three(records);result['issues']=sorted(set(result['issues']+issues))
    result['status']='NOT_PASSED' if result['issues'] else 'PASSED'
    return result
