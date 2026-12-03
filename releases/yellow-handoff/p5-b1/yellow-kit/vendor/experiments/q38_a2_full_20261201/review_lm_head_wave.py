"""Development review of vocabulary-owner writes and explicit nonowner guards."""
import argparse,hashlib,json
from pathlib import Path
from experiments.q38_a2_full_20261201.review_persistent_wave import owner_chain


def review(d):
    issues=[];summary=[];previous=None
    def check(ok,why):
        if not ok:issues.append(why)
    check(d.get('status')=='TWO_OWNER_ROW12_LM_HEAD_WEIGHT_EXAMPLE_COMPLETE_NOT_RELEASE_QUALIFICATION','RUN_INCOMPLETE')
    check(d.get('mode')=='persistent_row12_lm_head_weight_example','WRONG_VARIANT')
    check(d.get('missing_permit',{}).get('exit_code')==4,'MISSING_PERMIT')
    scopes=d.get('scopes',[]);check(len(scopes)==2 and len({s.get('owner') for s in scopes})==2,'TWO_OWNERS')
    for s in scopes:
        owner=s.get('owner');disable=s.get('disable',{});base=s.get('baseline',[])
        check(bool(base) and base==s.get('off')==s.get('health'),'FULL_HIDDEN_LOGITS_RECOVERY')
        check({r.get('rank') for r in base}=={0,1},'TRACE_RANKS')
        for r in base:
            check(r.get('all_finite') is True,'BASELINE_FINITE')
            for key in ('hidden','logits'):
                values=r.get('output',{}).get(key,[])
                check(len(values)==4 and all(v and all(x.get('finite') is True and len(x.get('sha256',''))==64 for x in v) for v in values),'FOUR_COMPLETE_STEPS')
        warm=s.get('warmup',[]);check(len(warm)>=2 and warm[-1]==warm[-2],'STABLE_WARMUP')
        check(s.get('fault_hidden_changed') is True and s.get('fault_hidden')!=base,'FINAL_LOGITS_EFFECT')
        check(all(disable.get('recovery',{}).get(k) is True for k in ('bytes_restored','resources_zero','canary_exact','restored')),'THREE_PART_RECOVERY')
        c=disable.get('canary',{});check(bool(c.get('before')) and c.get('before')==c.get('after'),'CANARY_EXACT')
        rows=disable.get('cleanup',{}).get('disable',[]);workers=[r.get('worker') for r in rows]
        check(len(rows)==2 and [w.get('rank') for w in workers if isinstance(w,dict)]==[0,1],'WORKER_RANKS')
        check(previous is None or previous==workers,'SAME_WORKERS');previous=workers
        for row in rows:
            rank=row['worker']['rank'];state=row.get('response',{}).get('provider_state',{})
            events=state.get('events',[]);readers=state.get('readers',[]);samplers=state.get('sampler_readers',[])
            check(owner_chain(s,row) and not state.get('failure'),'STATE_OWNER_OR_FAILURE')
            check(state.get('target_token_ids')==[10,11,12] and state.get('named_variant')=='token_rows_10_11_12_half','TARGET_ROW_IDENTITY')
            check(len(readers)==4 and len(samplers)==4,'FOUR_REAL_READERS')
            check(all(r.get('request_id') and r.get('consumed') is True and r.get('failed') is False for r in samplers),'SAMPLER_REAL_CONSUMER')
            check({r.get('request_id') for r in readers}=={r.get('request_id') for r in samplers} and len({r.get('request_id') for r in readers})==1,'HEAD_SAMPLER_REQUEST_JOIN')
            if rank==0:
                check(state.get('local_rows')==[10,11,12] and state.get('guard_reason') is None,'VOCAB_OWNER')
                check(len(events)==1 and all(all(e.get(k)==1 for k in ('observed','eligible','attempted','applied','consumed','restored')) and e.get('failed')==0 and 0<=e.get('changed',-1)<=1 and e.get('restore_kind')=='BYTE_EXACT_SAME_ALLOCATION_GENERATION' for e in events),'OWNED_WRITE_COUNTS')
                check(state.get('reader_observations')==4 and all(r.get('consumed') is True and r.get('guard') is False for r in readers),'HEAD_REAL_CONSUMER')
                check(any(r.get('paired_output',{}).get('changed_elements',0)>0 for r in readers),'PAIRED_OPERATOR_EFFECT')
            else:
                check(state.get('local_rows')==[] and state.get('guard_reason')=='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK' and events==[] and state.get('reader_observations')==0,'NONOWNER_EXPLICIT_GUARD')
                check(all(r.get('guard') is True and not r.get('consumed') for r in readers),'NONOWNER_NO_FABRICATED_WRITE')
            check(state.get('derived_copy')=='SOURCE_AUDITED_NO_DERIVED_COPIES','DERIVED_SOURCE_PROOF')
            summary.append(dict(owner=owner,rank=rank,persistent_writes=len(events),actual_head_calls=len(readers),actual_sampler_calls=len(samplers),guard_reason=state.get('guard_reason')))
        check(s.get('detach',{}).get('status')=='PRODUCT_DETACHED','DETACH')
        cleanup=s.get('cleanup',[]);check({r.get('rank') for r in cleanup}=={0,1} and all(r.get('leases')==r.get('owners')==0 for r in cleanup),'ZERO_RESOURCES')
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),summary=summary,source_manifest_sha256=d.get('source_manifest_sha256'),qualification_granted=False,scope='DEVELOPMENT_WAVE_ONLY_FINAL_IDENTITY_REGRESSION_REQUIRED')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    raw=a.receipt.read_bytes();r=review(json.loads(raw));r['receipt_sha256']=hashlib.sha256(raw).hexdigest()
    with a.output.open('x',encoding='utf8') as f:json.dump(r,f,indent=2);f.write('\n')
    print(json.dumps(r,indent=2));raise SystemExit(r['status']!='PASSED')
