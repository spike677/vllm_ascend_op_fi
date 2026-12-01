"""Fail-closed review of the BLUE row38 product and missing-rank evidence."""
import hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def review(root,negative):
    evidence=root/'evidence' if (root/'evidence').is_dir() else root
    p=evidence/'report.json';d=json.loads(p.read_bytes());issues=[]
    def require(ok,label):
        if not ok:issues.append(label)
    require(d.get('status')=='TWO_OWNERS_COMPLETE_MISSING_RANK_NEGATIVE_PENDING','PRODUCT_RUN_NOT_COMPLETE')
    scopes=d.get('scopes',[]);require(len(scopes)==2,'TWO_OWNERS_REQUIRED')
    neg=d.get('missing_permit',{})
    require(neg.get('exit_code')==4 and 'EXTERNAL_CURRENT_ACCEPTANCE_PERMIT_REQUIRED' in neg.get('refusal_codes',[]),'MISSING_PERMIT_NOT_PROVEN')
    controls=d.get('site_negatives',[])
    require({r.get('rank') for r in controls}=={0,1} and all(r.get('wrong_layer')=='ROW38_TARGET_LAYER_UNREVIEWED' and r.get('unknown_mode')=='ROW38_UNKNOWN_MODE' for r in controls),'SITE_NEGATIVES')
    rank_events={}
    for rank in [0,1]:
        sidecar=evidence/('row38-rank'+str(rank)+'.jsonl')
        rank_events[rank]=[json.loads(s) for s in sidecar.read_text().splitlines()] if sidecar.exists() else []
        require(len(rank_events[rank])==2,'TWO_FAULT_REQUEST_SIDECARS_RANK'+str(rank))
    summary=[]
    workers=[];owners=[]
    for i,s in enumerate(scopes):
        workers.append(s.get('members'));owners.append(s.get('owner'))
        phases=[s.get(k,{}) for k in ('normal','fault','off','health')]
        traces=[x.get('trace',[]) for x in phases]
        require(all(len(x)==2 for x in traces),'TRACE_RANKS_SCOPE'+str(i))
        require(bool(traces[0]) and traces[0]==traces[2]==traces[3],'FULL_RECOVERY_SCOPE'+str(i))
        for trace in traces:
            require({r.get('rank') for r in trace}=={0,1},'TRACE_RANK_IDS')
            for r in trace:
                for kind in ('hidden','logits'):
                    steps=r.get(kind,[])
                    require(len(steps)==16 and all(len(step)>0 and all(v.get('finite') and len(v.get('sha256',''))==64 for v in step) for step in steps),'FULL_FINITE_'+kind.upper())
        for rank in [0,1]:
            if len(rank_events[rank])<=i:continue
            row=rank_events[rank][i];events=row.get('events',[])
            require(row.get('resources_zero') and row.get('rank')==rank,'SIDECAR_RESOURCES_OR_RANK')
            require(len(row.get('forward_calls',[]))==16 and all(row['forward_calls']),'PREFILL_DECODE_COVERAGE')
            require(bool(events),'NO_EVENTS')
            require(all(e.get('eligible') and e.get('applied') and e.get('consumed') and e.get('restored') and not e.get('failed') and e.get('original_argument_unchanged') and e.get('before_sha256')==e.get('restored_sha256') for e in events),'EVENT_CONSUMER_RESTORE')
            pairs=[e['paired_reference'] for e in events if 'paired_reference' in e]
            require(len(pairs)==16 and all(p.get('changed_elements',0)>0 and p.get('max_abs_error',0)>0 for p in pairs),'PAIRED_REAL_COLLECTIVE_EFFECT')
            summary.append(dict(owner_index=i,rank=rank,applied=len(events),changed=sum(e.get('changed',0)>0 for e in events),changed_elements=sum(e.get('changed_elements',0) for e in events),paired_samples=len(pairs)))
        fixed=s.get('fixed_token_changes_by_rank',[])
        require({x.get('rank') for x in fixed}=={0,1} and all(len(x.get('positions',[]))==16 and all(p.get('probability_values_changed') for p in x['positions']) for x in fixed),'PROBABILITY_POSITION_COVERAGE')
        normal_logp=s.get('normal',{}).get('choices',[{}])[0].get('logprobs',{}).get('token_logprobs',[])
        fault_logp=s.get('fault',{}).get('choices',[{}])[0].get('logprobs',{}).get('token_logprobs',[])
        require(len(normal_logp)==len(fault_logp)==16 and all(a is not None and b is not None and a!=b for a,b in zip(normal_logp,fault_logp)),'GENERATED_TOKEN_LOGPROB_EFFECT')
        require(s.get('disable',{}).get('recovery',{}).get('restored'),'PRODUCT_RECOVERY_REQUIRED')
        requests=s.get('status',{}).get('requests',[])
        require(len(requests)==1,'ONE_REAL_FAULT_REQUEST_REQUIRED')
        for req in requests:
            require({r.get('rank') for r in req.get('ranks',[])}=={0,1},'PRODUCT_RANKS')
            for r in req.get('ranks',[]):
                c=r.get('coverage',{});require(c.get('observed',0)>0 and all(c.get(k)==c.get('observed') for k in ('eligible','attempted','applied','consumed','restored')) and c.get('failed')==0 and 0<=c.get('changed',-1)<=c.get('applied',-1),'EIGHT_COUNTERS')
        require(all(all(r.get(k)==0 for k in ('leases','owners','bindings','wrappers')) for r in s.get('audit',[])) and len(s.get('audit',[]))==2,'FINAL_RESOURCE_AUDIT')
    require(len(workers)==2 and workers[0]==workers[1],'SAME_WORKERS_REQUIRED')
    require(len(owners)==2 and all(type(o) is str and o for o in owners) and len(set(owners))==2,'TWO_DISTINCT_OWNERS_REQUIRED')
    if negative is None:issues.append('MISSING_RANK_HCCL_NEGATIVE_PENDING')
    else:
        n=json.loads((negative/'evidence/report.json').read_bytes())
        require(n.get('status')=='PASSED' and n.get('actual_hccl_entry') and n.get('rank0_exit',0)!=0 and n.get('all_children_reaped'),'MISSING_RANK_REAL_HCCL')
    result=dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),summary=summary,report_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),source_manifest_sha256=d.get('source_manifest_sha256'),combination='BLUE_A2_QWEN38_W8A8_TP2_026',qualification_granted=False)
    return result

if __name__=='__main__':
    root=HERE/'evidence'/sys.argv[1];n=HERE/'evidence'/sys.argv[2] if len(sys.argv)>2 else None
    result=review(root,n);(HERE/(sys.argv[1]+'-review.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2));raise SystemExit(result['status']!='PASSED')
