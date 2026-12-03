"""Independent W5 development checks; never grants final identity qualification."""
import argparse,copy,hashlib,json
from pathlib import Path
from tools.review_persistent_example import review as base_review


def owner_chain(scope,stopped):
    # Runtime _Lease carries the group owner in its ticket, while the provider
    # receives a distinct per-rank native_owner nonce. They must not be equated.
    worker=stopped.get('worker');ticket=stopped.get('ticket',{});state=stopped.get('response',{}).get('provider_state',{})
    nonce=state.get('owner');generation=state.get('generation')
    if not isinstance(worker,dict) or ticket.get('worker')!=worker or ticket.get('owner')!=scope.get('owner'):return False
    if not isinstance(nonce,str) or not nonce or generation!=ticket.get('generation'):return False
    for phase in ('enable','status'):
        rows=[r for r in scope.get(phase,{}).get('ranks',[]) if r.get('worker')==worker]
        if len(rows)!=1:return False
        row=rows[0];provider=row.get('response',{}).get('provider_state',{})
        if row.get('ticket')!=ticket or provider.get('owner')!=nonce or provider.get('generation')!=generation:return False
    return stopped.get('response',{}).get('ticket')==ticket


def review(data):
    if data.get('mode')!='persistent_row21_param_perturb_example':
        return dict(passed=False,issues=['UNSUPPORTED_PERSISTENT_WAVE'],qualification_granted=False)
    # Reuse existing recovery/count checks without editing the receipt.
    proxy=copy.deepcopy(data)
    expected='TWO_OWNER_ROW21_PARAM_PERTURB_EXAMPLE_COMPLETE_NOT_RELEASE_QUALIFICATION'
    if data.get('status')==expected:proxy['status']='TWO_OWNER_WEIGHT_EXAMPLE_COMPLETE_NOT_RELEASE_QUALIFICATION'
    result=base_review(proxy);issues=result['issues']
    for s in data.get('scopes',[]):
        prefix=str(s.get('owner'))+':'
        baseline=s.get('baseline',[]);off=s.get('off');health=s.get('health')
        if not baseline or baseline!=off or off!=health:issues.append(prefix+'FULL_OFF_HEALTH_DIFFER')
        if len(baseline)!=2 or {r.get('rank') for r in baseline}!={0,1}:issues.append(prefix+'TRACE_RANKS')
        for r in baseline:
            for key in ('hidden','logits'):
                steps=r.get('output',{}).get(key,[])
                if len(steps)!=4 or any(not step or any(v.get('finite') is not True or len(v.get('sha256',''))!=64 for v in step) for step in steps):
                    issues.append(prefix+'FULL_FINITE_FOUR_STEPS_'+key)
        warm=s.get('warmup',[])
        if len(warm)<2 or warm[-2]!=warm[-1] or any(not r.get('all_finite') for r in warm[-1]):issues.append(prefix+'STABLE_WARMUP')
        if s.get('fault_hidden_changed') is not True or s.get('fault_hidden')==baseline:issues.append(prefix+'FINAL_MODEL_EFFECT_MISSING')
        for row in s.get('disable',{}).get('cleanup',{}).get('disable',[]):
            state=row.get('response',{}).get('provider_state',{})
            if not owner_chain(s,row):issues.append(prefix+'OWNER_TICKET_CHAIN_MISMATCH')
            if state.get('named_variant')!='scale_add_0p001':issues.append(prefix+'WRONG_NAMED_VARIANT')
            if not 0<state.get('reserved_backup_bytes',0)<=256*1024*1024:issues.append(prefix+'BACKUP_BUDGET')
            reads=state.get('readers',[])
            if len(reads)!=4 or len({x.get('request_id') for x in reads})!=1:issues.append(prefix+'FOUR_REAL_READER_STEPS')
            if any(len(x.get('input_before_sha256',''))!=64 or len(x.get('input_after_sha256',''))!=64 or not x.get('paired_output') for x in reads):issues.append(prefix+'PAIRED_OPERATOR_EVIDENCE')
            if not any(x.get('paired_output',{}).get('changed_elements',0)>0 for x in reads):issues.append(prefix+'PAIRED_OPERATOR_NO_EFFECT')
    result.update(passed=not issues,issues=sorted(set(issues)),source_manifest_sha256=data.get('source_manifest_sha256'),
        scope='DEVELOPMENT_WAVE_ONLY_FINAL_IDENTITY_REGRESSION_REQUIRED',qualification_granted=False)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    raw=a.receipt.read_bytes();r=review(json.loads(raw));r['receipt_sha256']=hashlib.sha256(raw).hexdigest()
    with a.output.open('x',encoding='utf8') as f:json.dump(r,f,indent=2);f.write('\n')
    print(json.dumps(r,indent=2));raise SystemExit(not r['passed'])
