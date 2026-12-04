"""Hashed, service-scoped baseline references for compressed acceptance records.

Reference resolution never grants qualification. Old inline records keep their
old requirements. New records must retain the exact Worker start identity,
implementation, request set and sampling parameters of their service baseline.
"""
import copy
from pathlib import Path
from .records import canonical,hexsha,load,sha_file


def validate_case_baseline(case):
    """Review view only: require finite, identical repeated baseline requests."""
    from .effect_recovery import review_recovery
    proof=dict(mechanism='quant.batch_shared_scale' if case.get('batched') else 'service-baseline',workers=[])
    if sorted(w.get('rank',-1) for w in case.get('workers',[]))!=[0,1]:
        raise ValueError('SERVICE_BASELINE_RANKS_REQUIRED')
    for worker in case['workers']:
        phases=copy.deepcopy(worker.get('phases',[]))
        repeats=[p for p in phases if p.get('phase')=='repeat1']
        if len(repeats)!=1:raise ValueError('SERVICE_BASELINE_REPEATS_REQUIRED')
        phases.extend(dict(copy.deepcopy(repeats[0]),phase=name) for name in ('fault','off','health'))
        proof['workers'].append(dict(rank=worker['rank'],phases=phases))
    result=review_recovery(proof)
    if result['status']!='PASSED':raise ValueError('SERVICE_BASELINE_UNSTABLE:'+','.join(result['issues']))
    return result


def original(ref,base=None):
    if not isinstance(ref,dict) or not ref.get('path') or not hexsha(ref.get('sha256')):
        raise ValueError('SERVICE_BASELINE_HASHED_ORIGINAL_REQUIRED')
    path=Path(ref['path'])
    if isinstance(base,dict):
        if path.name not in base:raise ValueError('SERVICE_ORIGINAL_NOT_IN_TRANSFER_MANIFEST')
        path=Path(base[path.name])
    elif base is not None:
        # An exported bundle retains original JSON bytes, including absolute
        # container paths. Different windows may use the same path; select the
        # original by its mandatory SHA, never by an ambiguous basename.
        archived=Path(base)/'originals'/ref['sha256']
        if archived.is_file():path=archived
        elif not path.is_absolute():path=Path(base)/path
    elif not path.is_absolute():path=Path('.')/path
    if not path.is_file() or sha_file(path)!=ref['sha256']:
        raise ValueError('SERVICE_BASELINE_ORIGINAL_SHA_MISMATCH')
    return load(path)


def resolve(record,base=None):
    ref=record.get('service_baseline')
    if ref is None:return None
    service=original(ref,base)
    if service.get('schema')!='dcat.service.baseline.v1':raise ValueError('SERVICE_BASELINE_SCHEMA')
    for key in ('implementation_sha256','tool_manifest_sha256','worker_identity','profile'):
        if not record.get(key) or record[key]!=service.get(key):
            raise ValueError('SERVICE_BASELINE_IDENTITY_MISMATCH:'+key)
    if not hexsha(service['implementation_sha256']) or not hexsha(service['tool_manifest_sha256']):
        raise ValueError('SERVICE_BASELINE_IDENTITY_MISSING')
    from .effect_consistency import process_keys
    if not process_keys(service['worker_identity']):raise ValueError('SERVICE_BASELINE_WORKER_START_REQUIRED')
    case=service.get('cases',{}).get(ref.get('case_id'))
    if not isinstance(case,dict):raise ValueError('SERVICE_BASELINE_CASE_REQUIRED')
    if (case.get('questions_sha256')!=record.get('questions',{}).get('sha256')
            or case.get('generation_tokens')!=record.get('questions',{}).get('generation_tokens')
            or not record.get('sampling') or case.get('sampling')!=record['sampling']):
        raise ValueError('SERVICE_BASELINE_REQUEST_OR_SAMPLING_MISMATCH')
    ranks=case.get('workers',[])
    if sorted(w.get('rank',-1) for w in ranks)!=[0,1]:raise ValueError('SERVICE_BASELINE_RANKS_REQUIRED')
    required={'baseline','repeat1'}
    if case.get('batched'):required.add('repeat2')
    if bool(case.get('batched'))!=(record.get('mechanism')=='quant.batch_shared_scale'):
        raise ValueError('SERVICE_BASELINE_BATCH_PROFILE_MISMATCH')
    for worker in ranks:
        names=[p.get('phase') for p in worker.get('phases',[])]
        if len(names)!=len(set(names)) or set(names)!=required:
            raise ValueError('SERVICE_BASELINE_REPEATS_REQUIRED')
        if worker.get('retained_tensor_bytes')!=0 or worker.get('full_logits_persisted') is not False:
            raise ValueError('SERVICE_BASELINE_SCALAR_ORIGINAL_REQUIRED')
        if type(worker.get('service_cache_bytes')) is not int or not 0<worker['service_cache_bytes']<=134217728:
            raise ValueError('SERVICE_BASELINE_BOUNDED_CPU_CACHE_REQUIRED')
    validate_case_baseline(case)
    return service,case


def expand(record,base=None):
    resolved=resolve(record,base)
    if resolved is None:return record
    _,case=resolved;out=copy.deepcopy(record)
    index=record.get('cycle_index')
    if type(index) is not int or index not in (0,1,2):raise ValueError('SERVICE_CYCLE_INDEX_REQUIRED')
    cross=record.get('cross_process_only',False)
    if type(cross) is not bool or (cross and index!=0):raise ValueError('SERVICE_CROSS_PROCESS_SINGLE_CYCLE_REQUIRED')
    required={'fault','off','health'}
    if index==0 and not cross and record.get('mechanism')!='external.row24_exponential_noise':required.add('fault_tf')
    if sorted(w.get('rank',-1) for w in out.get('workers',[]))!=[0,1]:
        raise ValueError('SERVICE_BASELINE_CYCLE_RANKS_REQUIRED')
    for worker in out['workers']:
        baseline=next(w for w in case['workers'] if w['rank']==worker['rank'])
        if worker.get('references')!=baseline.get('references'):
            raise ValueError('SERVICE_BASELINE_REFERENCE_CONTINUATION_MISMATCH')
        if any(p.get('phase') in ('baseline','repeat1','repeat2') for p in worker.get('phases',[])):
            raise ValueError('SERVICE_BASELINE_DUPLICATE_INLINE_PHASE')
        names=[p.get('phase') for p in worker.get('phases',[])]
        if len(names)!=len(set(names)) or set(names)!=required:
            raise ValueError('COMPRESSED_CYCLE_PHASE_CONTRACT')
        if 'fault_tf' in required:
            phase=next(p for p in worker['phases'] if p['phase']=='fault_tf')
            rows=phase.get('logits',[])
            expected={(logical,pos) for logical,ref in worker.get('references',{}).items() for pos in range(len(ref.get('token_ids',[])))}
            if (not expected or len(rows)!=len(expected)
                    or {(r.get('logical_request'),r.get('position')) for r in rows}!=expected
                    or phase.get('teacher_forcing') is not True or any(
                    r.get('statistics',{}).get('same_prefix') is not True for r in phase.get('logits',[]))):
                raise ValueError('COMPRESSED_FIRST_CYCLE_TEACHER_FORCING_UNPROVEN')
        worker['phases']=copy.deepcopy(baseline['phases'])+worker['phases']
    # The expanded object is a review view. Never save it as a new original.
    out.pop('service_baseline')
    return out


def verify_item_closing(record, closing, base=None):
    """Recompute a completed item's proof; a later service crash cannot erase it."""
    if closing.get('schema') != 'dcat.item.closing.v1':
        raise ValueError('ITEM_CLOSING_SCHEMA')
    service, _ = resolve(record, base)
    for key in ('implementation_sha256', 'tool_manifest_sha256', 'worker_identity', 'profile'):
        if closing.get(key) != service[key]:
            raise ValueError('ITEM_CLOSING_IDENTITY_MISMATCH:' + key)
    if (closing.get('mechanism') != record.get('mechanism')
            or closing.get('baseline_sha256') != record['service_baseline']['sha256']):
        raise ValueError('ITEM_CLOSING_BASELINE_OR_MECHANISM_MISMATCH')
    completed = original(closing.get('completed_result'), base)
    scopes = completed.get('scopes', []) + ([completed['reopen_scope']] if completed.get('reopen_scope') else [])
    if (len(scopes) != 3 or [s.get('index') for s in scopes] != [0, 1, 2]
            or scopes[0].get('owner') == scopes[1].get('owner')
            or scopes[1].get('owner') != scopes[2].get('owner')):
        raise ValueError('ITEM_CLOSING_THREE_COMPLETE_CYCLES_REQUIRED')
    if completed.get('identity', {}).get('mechanism') != record['mechanism']:
        raise ValueError('ITEM_CLOSING_RESULT_MECHANISM_MISMATCH')
    cycles = []
    for scope in scopes:
        cycle = original(scope.get('effect_raw'), base)
        if (cycle.get('cycle_index') != scope['index'] or cycle.get('owner') != scope['owner']
                or scope.get('worker_identity') != service['worker_identity']
                or cycle.get('worker_identity') != service['worker_identity']
                or cycle.get('service_baseline') != record['service_baseline']
                or cycle.get('mechanism') != record['mechanism']
                or cycle.get('implementation_sha256') != record['implementation_sha256']
                or cycle.get('deployment_sha256') != record['deployment_sha256']):
            raise ValueError('ITEM_CLOSING_CYCLE_ASSOCIATION_MISMATCH')
        if not scope.get('detached'):
            raise ValueError('ITEM_CLOSING_DETACH_REQUIRED')
        ranks = scope.get('evidence', {}).get('ranks', [])
        from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import policy,AUTO,MEASURED
        protocol=policy(record.get('recovery_protocol',AUTO))
        if protocol==MEASURED:
            from .measured_registration import verify as verify_measurement
            verify_measurement(dict(record,expected_ranks=[0,1]),cycle,scope,base=base)
        fields=('consumer','bytes_restored','resources_zero')+(('canary_exact',) if protocol==AUTO else ())
        if (sorted(r.get('rank', -1) for r in ranks) != [0, 1]
                or any(r.get('owner') != scope['owner'] or any(r.get(k) is not True
                    for k in fields) or protocol==MEASURED and r.get('canary_exact') is not None for r in ranks)):
            raise ValueError('ITEM_CLOSING_RANK_RECOVERY_UNPROVEN')
        cycles.append(cycle)
    if not any(canonical(cycle) == canonical(record) for cycle in cycles):
        raise ValueError('ITEM_CLOSING_RECORD_NOT_IN_COMPLETED_RESULT')
    from .effect_recovery import review_recovery
    # This expands against the service's original baseline, never a fresh local baseline.
    recovery = review_recovery(expand(cycles[-1], base))
    if recovery['status'] != 'PASSED':
        raise ValueError('ITEM_CLOSING_NOT_BITWISE_EXACT:' + ','.join(recovery['issues']))
    return True


def verify_closing(record,closing_ref,base=None):
    resolved=resolve(record,base)
    if resolved is None:return True
    service,case=resolved;closing=original(closing_ref,base)
    if closing.get('invalidated') is True:
        raise ValueError('SERVICE_SEGMENT_INVALIDATED')
    if closing.get('schema') == 'dcat.item.closing.v1':
        return verify_item_closing(record, closing, base)
    if closing.get('schema') == 'dcat.service.checkpoint.v1':
        return verify_checkpoint(record, closing, base)
    if (closing.get('schema')!='dcat.service.closing.v1'
            or closing.get('baseline_sha256')!=record['service_baseline']['sha256']):
        raise ValueError('SERVICE_CLOSING_BASELINE_MISMATCH')
    for key in ('implementation_sha256','tool_manifest_sha256','worker_identity','profile'):
        if closing.get(key)!=service[key]:raise ValueError('SERVICE_CLOSING_IDENTITY_MISMATCH:'+key)
    release=closing.get('cache_release',[])
    if (sorted(r.get('rank',-1) for r in release)!=[0,1]
            or any(r.get('service_cache_bytes')!=0 or type(r.get('released_cpu_bytes')) is not int
                   or r['released_cpu_bytes']<=0 for r in release)):
        raise ValueError('SERVICE_CLOSING_CACHE_RELEASE_UNPROVEN')
    return verify_observation_cases(service, closing)


def verify_checkpoint(record, checkpoint, base=None):
    if checkpoint.get('schema') != 'dcat.service.checkpoint.v1' or checkpoint.get('invalidated') is True:
        raise ValueError('CHECKPOINT_INVALID')
    service, _ = resolve(record, base)
    for key in ('implementation_sha256','tool_manifest_sha256','worker_identity','profile'):
        if checkpoint.get(key) != service[key]:
            raise ValueError('CHECKPOINT_IDENTITY_MISMATCH:'+key)
    if checkpoint.get('baseline_sha256') != record['service_baseline']['sha256']:
        raise ValueError('CHECKPOINT_BASELINE_MISMATCH')
    audit = checkpoint.get('resource_audit', [])
    if (sorted(r.get('rank',-1) for r in audit) != [0,1]
            or any(type(r.get(k)) is not int or r[k] != 0 for r in audit
                   for k in ('leases','owners','bindings','wrappers'))):
        raise ValueError('CHECKPOINT_RESOURCE_ZERO_UNPROVEN')
    refs = checkpoint.get('completed_items', [])
    if (not refs or len(refs) % 6 or checkpoint.get('completed_count') != len(refs)):
        raise ValueError('CHECKPOINT_SIX_ITEM_BOUNDARY_REQUIRED')
    certificates = [original(ref, base) for ref in refs]
    names = [c.get('mechanism') for c in certificates]
    if len(names) != len(set(names)) or any(c.get('schema') != 'dcat.item.closing.v1' for c in certificates):
        raise ValueError('CHECKPOINT_DISTINCT_ITEM_PROOFS_REQUIRED')
    matched = [c for c in certificates if c.get('mechanism') == record['mechanism']]
    if len(matched) != 1:
        raise ValueError('ITEM_AFTER_CHECKPOINT_NOT_COVERED')
    verify_item_closing(record, matched[0], base)
    return verify_observation_cases(service, checkpoint)


def verify_observation_cases(service, closing):
    # A segment checkpoint and a normal service end cover every stimulus set.
    # Checkpoints retain the baseline cache; only a normal end releases it.
    if set(closing.get('cases',{}))!=set(service['cases']):
        raise ValueError('SERVICE_CLOSING_ALL_CASES_REQUIRED')
    from .effect_recovery import review_recovery
    for case_id,b in service['cases'].items():
        final=closing['cases'][case_id]
        if sorted(w.get('rank',-1) for w in final.get('workers',[]))!=[0,1]:
            raise ValueError('SERVICE_CLOSING_RANKS_REQUIRED')
        proof={'mechanism':'quant.batch_shared_scale' if b.get('batched') else 'service-baseline','workers':[]}
        for normal in b['workers']:
            w=next(w for w in final['workers'] if w['rank']==normal['rank'])
            if (len(w.get('phases',[]))!=1 or w['phases'][0].get('phase')!='closing'
                    or w.get('retained_tensor_bytes')!=0 or w.get('full_logits_persisted') is not False):
                raise ValueError('SERVICE_CLOSING_COMPLETE_SCALAR_PHASE_REQUIRED')
            end=w['phases'][0]
            phases=copy.deepcopy(normal['phases'])
            phases.extend(dict(copy.deepcopy(end),phase=name) for name in ('fault','off','health'))
            proof['workers'].append(dict(rank=w['rank'],phases=phases))
        result=review_recovery(proof)
        if result['status']!='PASSED':raise ValueError('SERVICE_CLOSING_NOT_BITWISE_EXACT:'+','.join(result['issues']))
    return True
