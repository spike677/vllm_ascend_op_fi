"""Conservative full-fingerprint and actual-site comparison, no qualification grant."""
import hashlib
from .records import canonical
from .effect_modalities import VISUAL_PREFILL_MECHANISMS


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
    visual=record.get('mechanism') in VISUAL_PREFILL_MECHANISMS
    kv_decode=record.get('mechanism')=='41.tail_column'
    query_prefill=record.get('mechanism')=='28.fia.query_partition_proxy'
    batch_decode=record.get('mechanism')=='quant.batch_shared_scale'
    sampler=record.get('mechanism')=='external.row24_exponential_noise'
    vocab=record.get('mechanism')=='external.row12_lm_head_weight'
    vocab_layout=[];vocab_guards=[]
    kv_misdirect=record.get('mechanism') in ('external.row40_in_block','external.row40_cross_block')
    kv_guards=[]
    expected_tokens=16 if record.get('mechanism') in ('external.row38_entry_int8','external.row38_hccl_int8') else 4
    if record.get('questions',{}).get('generation_tokens',4)!=expected_tokens:
        issues.append('DECLARED_GENERATION_RANGE_MISMATCH')
    workers=record.get('workers',[])
    if sorted(w.get('rank',-1) for w in workers)!=[0,1]:issues.append('EXACT_TP2_RANKS_REQUIRED')
    for worker in sorted(record['workers'],key=lambda w:w['rank']):
        rank=worker['rank'];phase=next(p for p in worker['phases'] if p['phase']=='fault')
        positions={}
        if not phase.get('hidden_calls'):issues.append('FULL_HIDDEN_CALL_JOIN_MISSING')
        from .hidden_rows import normalized
        calls=phase.get('hidden_calls',[])
        try:hidden.extend(dict(rank=rank,**call) for call in (normalized(calls) if any('request_tensors' in c for c in calls) else calls))
        except (ValueError,KeyError,TypeError) as error:issues.append('FULL_HIDDEN_SLICE_INVALID:'+str(error))
        observations=phase.get('hit_observations',[])
        if not observations or any(o.get('status')!='ACTUAL_SITE_EVENTS' for o in observations):
            issues.append('ACTUAL_HIT_LOCATION_UNPROVEN')
        if visual:
            refs=worker.get('references',{})
            for o in observations:
                if o.get('execution_scope')!='VISUAL_ENCODER_PREFILL' or not o.get('image_identifiers'):
                    issues.append('VISUAL_REAL_ENCODER_SCOPE_UNPROVEN')
                for h in o.get('hits',[]):
                    for request in h.get('requests',[]):
                        ref=refs.get(request['logical_request'],{})
                        if request['generation_position']!=0 or ref.get('image_identifiers')!=o.get('image_identifiers'):
                            issues.append('VISUAL_HIT_IMAGE_OR_PREFILL_MISMATCH')
            for row in phase['logits']:
                if not row.get('image_identifiers') or row['image_identifiers']!=refs.get(row['logical_request'],{}).get('image_identifiers'):
                    issues.append('VISUAL_LOGITS_IMAGE_JOIN_UNPROVEN')
        hits.extend(dict(rank=rank,**hit) for o in observations for hit in o.get('hits',[]))
        for row in phase['logits']:
            s=row['statistics'];key=(rank,row['logical_request'])
            positions.setdefault(row['logical_request'],[]).append(row['position'])
            requests[key]=requests.get(key,False) or s['base_sha256']!=s['fault_sha256'] or any(s['fault_nonfinite'][k] for k in ('nan','posinf','neginf'))
            logits.append(dict(rank=rank,logical_request=row['logical_request'],position=row['position'],sha256=s['fault_sha256']))
        if sampler:
            if record.get('sampler_effect')!='TOKEN_DISTRIBUTION_NO_LOGITS_CHANGE_REQUIREMENT':
                issues.append('SAMPLER_EFFECT_SEMANTICS_UNDECLARED')
            for observation in observations:
                for hit in observation.get('hits',[]):
                    proof=hit.get('sampling_evidence',{})
                    valid=(type(proof.get('score_changed_elements')) is int and proof['score_changed_elements']>=0
                        and type(proof.get('changed_elements')) is int and proof['changed_elements']>0
                        and all(isinstance(proof.get(k),str) and len(proof[k])==64 for k in
                            ('before_sha256','consumer_input_sha256','restored_sha256','sampling_score_sha256','model_probability_sha256'))
                        and proof['before_sha256']==proof['restored_sha256']
                        and proof['before_sha256']!=proof['consumer_input_sha256'])
                    if not valid:issues.append('SAMPLER_REAL_VALUE_CONSUMER_UNPROVEN')
                    for request in hit.get('requests',[]):
                        key=(rank,request['logical_request'])
                        if key not in requests:issues.append('SAMPLER_REQUEST_JOIN_UNPROVEN')
                        elif valid and proof['score_changed_elements']>0:requests[key]=True
        if len(positions)!=8 or any(sorted(v)!=list(range(expected_tokens)) for v in positions.values()):
            issues.append('EIGHT_REQUESTS_'+str(expected_tokens)+'_POSITIONS_PER_RANK_REQUIRED')
        joined={(request['logical_request'],request['generation_position'])
                for observation in observations for hit in observation.get('hits',[]) for request in hit.get('requests',[])}
        vocab_excluded=set()
        if vocab:
            layouts=[]
            for observation in observations:
                layout=observation.get('vocab_ownership',{});layouts.append(layout)
                start,end=layout.get('start'),layout.get('end');guard=layout.get('guard')
                valid=(type(start) is int and type(end) is int and 0<=start<end
                    and layout.get('target_token_ids')==[10,11,12] and type(guard) is bool)
                local=[t for t in (10,11,12) if start<=t<end] if valid else None
                if (not valid or local!=([] if guard else [10,11,12])
                        or observation.get('execution_scope')!='VOCABULARY_SHARDED_WEIGHT'):
                    issues.append('VOCAB_ACTUAL_OWNERSHIP_UNPROVEN')
                if guard and observation.get('hits'):issues.append('VOCAB_NONOWNER_FALSE_HIT')
                for call in observation.get('ineligible_calls',[]):
                    if (not guard or call.get('reason')!='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'
                            or call.get('applied') is not False or call.get('failed') is not False
                            or not call.get('site') or not call.get('requests')):
                        issues.append('VOCAB_NONOWNER_GUARD_UNPROVEN')
                    vocab_guards.append(dict(rank=rank,**call))
                    vocab_excluded.update((r['logical_request'],r['generation_position']) for r in call.get('requests',[]))
            if not layouts or any(x!=layouts[0] for x in layouts):issues.append('VOCAB_OWNERSHIP_DRIFT')
            else:vocab_layout.append(dict(rank=rank,**layouts[0]))
        if kv_decode:
            excluded=set()
            for observation in observations:
                if observation.get('execution_scope')!='KV_PAGED_DECODE':issues.append('KV_ACTUAL_DECODE_SCOPE_UNPROVEN')
                for call in observation.get('ineligible_calls',[]):
                    if (call.get('reason')!='PREFILL_DIRECT_KV_NOT_PAGED_DECODE' or call.get('applied') is not False
                            or call.get('failed') is not False or not call.get('site') or not call.get('requests')):
                        issues.append('KV_INELIGIBLE_REASON_UNPROVEN')
                    for request in call.get('requests',[]):
                        if request['generation_position']!=0:issues.append('KV_DECODE_CALL_INCORRECTLY_EXCLUDED')
                        excluded.add((request['logical_request'],request['generation_position']))
            if excluded!={(logical,0) for logical in positions}:issues.append('KV_PREFILL_OBSERVATION_INCOMPLETE')
            if any(pos==0 for _,pos in joined):issues.append('KV_PREFILL_HIT_CONTRADICTS_DECODE_SCOPE')
        batch_excluded=set()
        if query_prefill:
            for observation in observations:
                if observation.get('execution_scope')!='FRESH_PREFILL_QUERY_PARTITION':issues.append('QUERY_PREFILL_SCOPE_UNPROVEN')
                for call in observation.get('ineligible_calls',[]):
                    if (call.get('reason')!='DECODE_OR_CACHED_PREFIX_OUTSIDE_PREFILL_VARIANT'
                            or call.get('applied') is not False or call.get('failed') is not False
                            or not call.get('site') or not call.get('requests')):issues.append('QUERY_DECODE_EXCLUSION_UNPROVEN')
                    for r in call.get('requests',[]):
                        if r['generation_position']<=0:issues.append('QUERY_FRESH_PREFILL_EXCLUDED')
                        batch_excluded.add((r['logical_request'],r['generation_position']))
            if any(pos!=0 for _,pos in joined):issues.append('QUERY_DECODE_FALSE_HIT')
            if batch_excluded!={(logical,pos) for logical in positions for pos in range(1,expected_tokens)}:
                issues.append('QUERY_DECODE_OBSERVATION_INCOMPLETE')
        if kv_misdirect:
            for observation in observations:
                if observation.get('execution_scope')!='REQUEST_OWNED_KV_WRITE':issues.append('KV_WRITE_SCOPE_UNPROVEN')
                for call in observation.get('ineligible_calls',[]):
                    if (call.get('reason')!='ROW40_NO_PREVIOUS_OWNED_UNLEASED_SLOT'
                            or call.get('applied') is not False or call.get('failed') is not False
                            or not call.get('site') or not call.get('requests')):
                        issues.append('KV_MISDIRECT_INELIGIBLE_CALL_UNPROVEN')
                    kv_guards.append(dict(rank=rank,**call))
                    batch_excluded.update((r['logical_request'],r['generation_position']) for r in call.get('requests',[]))
            if {logical for logical,_ in joined}!=set(positions):issues.append('KV_REQUEST_WITHOUT_ELIGIBLE_WRITE')
        if batch_decode:
            for observation in observations:
                if observation.get('execution_scope')!='BATCH_REAL_DECODE_FRAMES':issues.append('BATCH_REAL_FRAME_SCOPE_UNPROVEN')
                for eligible,call in ([(True,c) for c in observation.get('hits',[])]+[(False,c) for c in observation.get('ineligible_calls',[])]):
                    rs=call.get('requests',[]);ps=[r['generation_position'] for r in rs]
                    if type(call.get('batch_frame')) is not int or not 1<=len(rs)<=8:issues.append('BATCH_REAL_FRAME_IDENTITY_MISSING')
                    if eligible:
                        if len(rs)<2 or any(p<=0 for p in ps) or call.get('method')!='_forward_decode':
                            issues.append('BATCH_ELIGIBLE_FRAME_CONTRADICTS_DECODE')
                    else:
                        reason=call.get('reason')
                        allowed=(reason=='PREFILL_OR_MIXED_BATCH_NOT_INJECTED' and 0 in ps and call.get('method')=='_forward_prefill') or (
                            reason=='DECODE_BATCH_SIZE_ONE' and len(ps)==1 and ps[0]>0 and call.get('method')=='_forward_decode')
                        if not allowed or call.get('failed') is not False or call.get('applied') is not False:
                            issues.append('BATCH_INELIGIBLE_REASON_UNPROVEN')
                        batch_excluded.update((r['logical_request'],r['generation_position']) for r in rs)
            if {logical for logical,_ in joined}!=set(positions):issues.append('BATCH_REQUEST_WITHOUT_ELIGIBLE_CALL')
        expected={(logical,pos) for logical,values in positions.items() for pos in values
            if (not visual or pos==0) and (not kv_decode or pos>0)}
        if not expected.issubset(joined|batch_excluded|vocab_excluded):issues.append('HIT_REQUEST_POSITION_COVERAGE_INCOMPLETE')
        if worker.get('retained_tensor_bytes')!=0:issues.append('COLLECTOR_RESOURCES_NOT_ZERO')
    if not hits or any(not h['applied'] for h in hits):issues.append('ELIGIBLE_SITE_NOT_APPLIED')
    if vocab:
        valid=(len(vocab_layout)==2 and all(type(x.get('start')) is int and type(x.get('end')) is int for x in vocab_layout))
        ordered=sorted(vocab_layout,key=lambda x:x.get('start',-1)) if valid else []
        if (not valid or sum(x.get('guard') is False for x in vocab_layout)!=1
                or ordered[0]['start']!=0 or ordered[0]['end']!=ordered[1]['start']):
            issues.append('VOCAB_GROUP_LAYOUT_UNPROVEN')
    rows=[dict(rank=k[0],logical_request=k[1],effect_observed=v) for k,v in sorted(requests.items())]
    logits.sort(key=lambda r:(r['rank'],r['logical_request'],r['position']))
    return dict(logits_sha256=hashlib.sha256(canonical(logits)).hexdigest(),
        hidden_sha256=hashlib.sha256(canonical(hidden)).hexdigest(),
        hit_locations_sha256=hashlib.sha256(canonical(dict(hits=hits,guards=vocab_guards,layout=vocab_layout) if vocab
            else dict(hits=hits,guards=kv_guards) if kv_misdirect else hits)).hexdigest(),
        hit_locations=hits,requests=rows,issues=sorted(set(issues)))


# This exception is a reviewed mechanism contract, never a caller-supplied flag.
ALIAS_NONDETERMINISTIC = '15.alias_detach'

def comparison_keys(records):
    return ('hit_locations_sha256',) if records and all(
        r.get('mechanism') == ALIAS_NONDETERMINISTIC for r in records) else (
        'logits_sha256','hidden_sha256','hit_locations_sha256')


def alias_effect_issues(records, fingerprints):
    if not records or not all(r.get('mechanism') == ALIAS_NONDETERMINISTIC for r in records):
        return []
    return ['ALIAS_CYCLE_WITHOUT_LOGITS_EFFECT:'+str(i) for i,f in enumerate(fingerprints)
            if not any(r['effect_observed'] for r in f['requests'])]


def review_three(records,*,documented_no_effect=None,service_closing=None,base=None):
    issues=[];documented_no_effect=documented_no_effect or {}
    completion_basis='INLINE_CYCLE_RECOVERY'
    if len(records)!=3:return dict(status='NOT_PASSED',issues=['THREE_CYCLES_REQUIRED'],qualification_granted=False)
    if any('service_baseline' in r for r in records):
        from .service_baseline import expand,verify_closing
        try:
            if not all('service_baseline' in r for r in records):raise ValueError('MIXED_BASELINE_PROTOCOLS')
            if [r.get('cycle_index') for r in records]!=[0,1,2] or any(r.get('cross_process_only') for r in records):
                raise ValueError('COMPRESSED_THREE_CYCLES_REQUIRED')
            if len({canonical(r['service_baseline']) for r in records})!=1:raise ValueError('SAME_SERVICE_BASELINE_REQUIRED')
            for r in records:verify_closing(r,service_closing,base)
            from .service_baseline import original
            completion_basis=original(service_closing,base)['schema']
            records=[expand(r,base) for r in records]
        except ValueError as error:return dict(status='NOT_PASSED',issues=[str(error)],qualification_granted=False)
    owners=[r['owner'] for r in records]
    if not process_keys(records[0].get('worker_identity',[])) or any(r.get('worker_identity')!=records[0]['worker_identity'] for r in records):
        issues.append('SAME_WORKER_GROUP_UNPROVEN')
    if owners[0]==owners[1] or owners[1]!=owners[2]:issues.append('SECOND_OWNER_MUST_BE_REOPENED_IN_CYCLE_THREE')
    for key in ('mechanism','implementation_sha256','deployment_sha256'):
        if len({r[key] for r in records})!=1:issues.append('CYCLE_IDENTITY_MISMATCH:'+key)
    fingerprints=[fingerprint(r) for r in records]
    from .effect_recovery import review_recovery
    recoveries=[review_recovery(r) for r in records]
    for recovery in recoveries:issues.extend(recovery['issues'])
    if len({canonical(r['ranks']) for r in recoveries})!=1:issues.append('CYCLE_BASELINE_FINGERPRINT_MISMATCH')
    for f in fingerprints:issues.extend(f['issues'])
    for key in comparison_keys(records):
        if len({f[key] for f in fingerprints})!=1:issues.append('CYCLE_FINGERPRINT_MISMATCH:'+key)
    issues.extend(alias_effect_issues(records, fingerprints))
    for i,f in enumerate(fingerprints):
        if len({r['logical_request'] for r in f['requests']})!=8:issues.append('EIGHT_FIXED_REQUESTS_REQUIRED')
        for request in f['requests']:
            if not request['effect_observed'] and records[0].get('mechanism') != ALIAS_NONDETERMINISTIC:
                reason=documented_no_effect.get(request['logical_request'])
                if not isinstance(reason,dict) or not reason.get('reason') or not reason.get('evidence_sha256'):
                    issues.append('REQUEST_WITHOUT_EFFECT_OR_EVIDENCE_REASON:'+str(i)+':'+request['logical_request'])
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),
        owners=owners,cycles=fingerprints,recovery_reviews=recoveries,documented_no_effect=documented_no_effect,
        completion_basis=completion_basis,
        comparison=('ALIAS15_NONDETERMINISTIC_FAULT; exact hits, exact recovery, effect each cycle'
            if records[0].get('mechanism') == ALIAS_NONDETERMINISTIC else
            'BITWISE_EXACT; B8 differences fail and require diagnosis; no noise exemption'),
        qualification_granted=False)


def review_processes(first,second,*,service_closings=None,base=None):
    issues=[]
    if 'service_baseline' in first or 'service_baseline' in second:
        from .service_baseline import expand,verify_closing
        try:
            if not all('service_baseline' in r for r in (first,second)) or not isinstance(service_closings,list) or len(service_closings)!=2:
                raise ValueError('CROSS_PROCESS_SERVICE_CLOSINGS_REQUIRED')
            if second.get('cross_process_only') is not True:raise ValueError('COMPRESSED_NEW_PROCESS_CYCLE_REQUIRED')
            for r,closing in zip((first,second),service_closings):verify_closing(r,closing,base)
            first,second=expand(first,base),expand(second,base)
        except ValueError as error:return dict(status='NOT_PASSED',issues=[str(error)],qualification_granted=False)
    a_ids=first.get('worker_identity',[]);b_ids=second.get('worker_identity',[])
    a_keys,b_keys=process_keys(a_ids),process_keys(b_ids)
    if not a_keys or not b_keys or set(a_keys)&set(b_keys):
        issues.append('NEW_WORKER_PROCESS_IDENTITY_UNPROVEN')
    for key in ('mechanism','implementation_sha256','deployment_sha256'):
        if first[key]!=second[key]:issues.append('CROSS_PROCESS_IDENTITY_MISMATCH:'+key)
    a,b=fingerprint(first),fingerprint(second);issues+=a['issues']+b['issues']
    from .effect_recovery import review_recovery
    issues+=review_recovery(first)['issues']+review_recovery(second)['issues']
    issues.extend(alias_effect_issues([first,second], [a,b]))
    for key in comparison_keys([first,second]):
        if a[key]!=b[key]:issues.append('CROSS_PROCESS_FINGERPRINT_MISMATCH:'+key)
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),qualification_granted=False)


def review_files(raw,*,base=None):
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
    if raw.get('cross_process_only') is True:
        from .service_baseline import verify_closing,expand
        if len(records)!=1 or records[0].get('cross_process_only') is not True:
            issues.append('CROSS_PROCESS_SINGLE_CYCLE_REQUIRED')
        else:
            try:
                verify_closing(records[0],raw.get('service_closing'),base)
                cycle=fingerprint(expand(records[0],base));issues.extend(cycle['issues'])
                from .effect_recovery import review_recovery
                issues.extend(review_recovery(expand(records[0],base))['issues'])
            except ValueError as error:issues.append(str(error))
        return dict(status='NOT_PASSED' if issues else 'PENDING_CROSS_PROCESS_COMPARISON',issues=sorted(set(issues)))
    result=review_three(records,service_closing=raw.get('service_closing'),base=base);result['issues']=sorted(set(result['issues']+issues))
    result['status']='NOT_PASSED' if result['issues'] else 'PASSED'
    return result
