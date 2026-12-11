"""One bounded role cohort using the existing injection/recovery protocol."""
import copy
import hashlib
import json
import time
from .b3_inject_proof import by_rank, ProofRejected


def kv_ledger_read_proven(status,site,applied,consumed,frame_record=None):
    # Prefill writes cache but can read its direct K argument; later decode
    # reads that cache. Equal write/read counts are not the KV contract.
    proofs=status.get('kv_restore_proofs',[])
    rows=[p for p in proofs if p.get('site')==site]
    requests=set(status.get('requests',[]))
    from .b3_kv_frame_proof import request_writes
    expected=request_writes(frame_record,status,site,applied,consumed)
    from collections import Counter
    joined=(expected is not None and Counter(p.get('request_id') for p in rows)==expected)
    return (applied>0 and consumed>0 and not status.get('kv_proof_records_dropped',0)
        and status.get('kv_proof_records_total')==len(proofs)
        and joined and bool(requests)
        and {p.get('request_id') for p in rows}==requests
        and all(p.get('boundary')=='ACTUAL_ENGINE_BEFORE_FREE'
            and p.get('generation') and p.get('bytes',0)>0
            and p.get('consumer_reads',0)>0
            and isinstance(p.get('before_sha256'),str) and len(p['before_sha256'])==64
            and p['before_sha256']==p.get('restored_sha256') for p in rows)
        and all(len({p['generation'] for p in rows if p['request_id']==rid})==1 for rid in requests))


def position_results(statuses,members,*,kind,recovery_proven,frame_records=None):
    rows=[];frames={}
    if frame_records is not None:
        if sorted(r['rank'] for r in frame_records)!=sorted(members):
            raise ProofRejected('P3_KV_FRAME_MEMBERS')
        frames={r['rank']:r for r in frame_records}
    for rank,status in by_rank(statuses,members).items():
        operations=status.get('consumer_operations',[])
        for target in status.get('targets',[]):
            site=target['name'];a,c,f=(target[k] for k in ('applied','consumed','failed'))
            ops=[dict(op) for op in operations if site in op.get('sites',[])][-16:]
            effects=target.get('effect') or []
            changed=any(e.get('changed_elements',0)>0 for e in effects)
            nonowner=(kind=='weight' and status.get('vocabulary_guards',{}).get(site)=='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK' and a==0)
            hit=a>0 or nonowner
            read=c>0 and f==0 and (kv_ledger_read_proven(status,site,a,c,frames.get(rank)) if kind=='kv' else kind=='weight' or a==c)
            reason=('ENTRY_NOT_REACHED' if not hit else 'RUNTIME_FAILURE' if f else
                    'READ_NOT_CONFIRMED' if not read else 'VALUE_CHANGE_NOT_OBSERVED' if not changed and not nonowner else
                    'RECOVERY_NOT_PROVEN' if not recovery_proven else None)
            # Seeing an operator in a read-only trace is never promoted to the
            # Consumption count. All retained records came from that tracker.
            rows.append(dict(rank=rank,site=site,applied=a,consumed=c,failed=f,
                binding_progress='validated' if reason is None else 'bound',reason=reason,
                value_changed=changed,guarded_nonowner=nonowner,recovery_proven=recovery_proven,
                operations=ops,operation_scope='LAST_64_CONSUMPTION_EVENTS; MAX_16_FOR_THIS_SITE',
                qualification_granted=False))
    return rows


async def trial_role(control,payload):
    started=time.monotonic()
    if control.mode!='daily' or set(payload)!={'name','role','owner'} or not all(type(v) is str and v for v in payload.values()):
        return control.refused('P3_ROLE_TRIAL_PAYLOAD',started)
    async with control.gate.control():
        if control.gate.quarantined or control.active is not None or control.recovery_context is not None:
            return control.refused('P3_ROLE_TRIAL_REQUIRES_CLEAN_SERVICE',started)
        await control.bootstrap()
        try:
            definition,digest=control.selected(payload['name'])
            if definition.get('scope')!=payload['role']:
                raise ValueError('P3_ROLE_TRIAL_SCOPE_MISMATCH')
            plan=control.validation.plan(payload['name'])
            if plan.get('recovery_check','bitwise') not in ('bitwise','engineering_observed_clean'):
                raise ValueError('P3_ROLE_TRIAL_REQUIRES_BITWISE_RECOVERY')
            identities=by_rank(await control.bounded_rpc('role_bindings',{'name':payload['name']}),control.members)
            for rank,row in identities.items():
                if row.get('role')!=payload['role'] or row.get('recipe_sha256')!=digest or not row.get('boot_id') or not row.get('identity_sha256') or not row.get('targets'):
                    raise ValueError('P3_ROLE_TRIAL_BINDING_IDENTITY')
            key=hashlib.sha256(json.dumps(dict(identities=identities,plan=plan),sort_keys=True).encode()).hexdigest()
            if key in control.role_trials:
                return dict(copy.deepcopy(control.role_trials[key]),cache_hit=True)
        except (ValueError,KeyError) as error:
            return control.refused(str(error),started)
        result=await control._verified_enable_locked({'name':payload['name'],'owner':payload['owner']},started)
        statuses=result.get('ranks') or result.get('trial_statuses')
        if result['exit_code']!=0:
            # A rejected enable contains per-rank refusals, not successful
            # status rows. Preserve that first result instead of replacing it
            # with an exception from the positional evidence reviewer.
            review_error=None
            try:
                positions=(position_results(statuses,control.members,kind=definition['kind'],recovery_proven=result.get('recovery_proven') is True)
                           if statuses else [])
            except ProofRejected as error:
                positions=[];review_error=str(error)
            return dict(result,role=payload['role'],positions=positions,position_review_error=review_error,
                        cache_hit=False,qualification_granted=False)
        # Keep ingress closed throughout the entire cohort; do not expose
        # ordinary requests between validation and clean.
        cleanup=await control._verified_clean_locked({},started)
        recovered=cleanup.get('recovery_proven') is True and cleanup['exit_code']==0
        positions=position_results(statuses,control.members,kind=definition['kind'],recovery_proven=recovered,
            frame_records=result.get('verification',{}).get('ranks') if definition['kind']=='kv' else None)
        status_map=by_rank(statuses,control.members)
        coverage=all([t['site'] for t in identities[r]['targets']]==[t['name'] for t in status_map[r].get('targets',[])] for r in control.members)
        if not coverage:
            for p in positions:p.update(binding_progress='bound',reason='ROLE_COHORT_COVERAGE_MISMATCH')
        passed=coverage and bool(positions) and all(p['binding_progress']=='validated' for p in positions)
        reply=dict(exit_code=0 if passed else 5 if cleanup.get('recovery_required') else 4,
            code='P3_ROLE_VALIDATED' if passed else 'P3_ROLE_NOT_FULLY_VALIDATED',
            role=payload['role'],name=payload['name'],identity_sha256=key,positions=positions,
            recovery_proven=recovered,recovery_required=cleanup.get('recovery_required',False),
            inject=result,cleanup=cleanup,cache_hit=False,qualification_granted=False,
            elapsed_seconds=time.monotonic()-started)
        if passed:
            # At most one result per recipe; a new boot/rule/config/target
            # identity replaces the old evidence instead of accumulating it.
            control.role_trials={k:v for k,v in control.role_trials.items() if v['name']!=payload['name']}
            control.role_trials[key]=copy.deepcopy(reply)
        return reply
