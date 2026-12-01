"""Independent, fail-closed review of real A.quant requests and per-call sidecars."""
import argparse
import hashlib
import json
from pathlib import Path


def review(root, family='quant'):
    raw=(root/'report.json').read_bytes();data=json.loads(raw)
    issues=[];summary=[];workers=[]
    def check(ok,reason):
        if not ok:issues.append(reason)
    def audit(rows):
        return {r.get('rank') for r in rows}=={0,1} and all(
            all(r.get(k)==0 for k in ('leases','owners','bindings','wrappers')) for r in rows)
    check(data.get('status')=='COMPLETE_PENDING_REVIEW','RUN_INCOMPLETE')
    if family not in ('quant','vision'):raise ValueError('REVIEW_FAMILY_UNKNOWN')
    expected={'external.quant_result_saturation':'saturation','external.row37_rounding_trunc':'rounding_trunc'} if family=='quant' else {'external.conv3d_compute_downcast':'compute_fp16'}
    check({i.get('mechanism') for i in data.get('mechanisms',[])}==set(expected),'MECHANISM_SET')
    for item in data.get('mechanisms',[]):
        name=item['mechanism'];variant=expected.get(name)
        if variant is None:continue
        prefix=name+':'
        check(item.get('missing_permit',{}).get('exit_code')==4,prefix+'MISSING_PERMIT')
        check(audit(item.get('negative_audit',[])),prefix+'NEGATIVE_RESOURCES')
        scopes=item.get('scopes',[])
        check(len(scopes)==2,prefix+'TWO_OWNERS')
        check(len({s.get('owner') for s in scopes})==2 and all(s.get('owner') for s in scopes),prefix+'OWNER_IDENTITIES')
        sides={}
        for rank in (0,1):
            path=root/(family+'-'+variant+'-rank'+str(rank)+'.jsonl')
            sides[rank]=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            check(len(sides[rank])==2,prefix+'SIDECARS_RANK_'+str(rank))
        for index,s in enumerate(scopes):
            label=prefix+str(index)+':'
            workers.append(s.get('members'))
            traces=[s.get(k,{}).get('trace',[]) for k in ('normal','fault','off','health')]
            check(bool(traces[0]) and traces[0]==traces[2]==traces[3],label+'FULL_RECOVERY')
            for phase in traces:
                check({r.get('rank') for r in phase}=={0,1},label+'TRACE_RANKS')
                for r in phase:
                    for key in ('hidden','logits'):
                        steps=r.get(key,[])
                        check(len(steps)==4 and all(step and all(v.get('finite') and len(v.get('sha256',''))==64 for v in step) for step in steps),label+'FULL_FINITE_'+key)
            check(audit(s.get('audit',[])),label+'AUDIT')
            recovery=s.get('disable',{}).get('recovery') or {}
            check(all(recovery.get(k) is True for k in ('bytes_restored','resources_zero','canary_exact','restored')),label+'PRODUCT_RECOVERY')
            requests=s.get('status',{}).get('requests',[])
            check(len(requests)==1,label+'REAL_REQUEST')
            changes=s.get('probability_changes',[])
            check({r.get('rank') for r in changes}=={0,1} and all(len(r.get('positions',[]))==4 and any(p.get('probability_values_changed') for p in r['positions']) for r in changes),label+'FINAL_PROBABILITY_EFFECT')
            for request in requests:
                check({r.get('rank') for r in request.get('ranks',[])}=={0,1},label+'REQUEST_RANKS')
                for r in request.get('ranks',[]):
                    rank=r['rank'];c=r.get('coverage',{});n=c.get('observed',0)
                    check(n>0 and all(c.get(k)==n for k in ('eligible','attempted','applied','consumed','restored')) and c.get('failed')==0 and 0<=c.get('changed',-1)<=n,label+'COUNTS_'+str(rank))
                    check(r.get('request_id')==request.get('request_id') and r.get('completed') and r.get('bytes_restored') and r.get('observed_model_steps')==4,label+'REQUEST_COMPLETION')
                    if rank not in sides or len(sides[rank])<=index:continue
                    side=sides[rank][index];events=side.get('events',[]);calls=side.get('forward_calls',[])
                    check(side.get('rank')==rank and side.get('owner')==s.get('owner') and side.get('resources_zero') and side.get('uncovered')==[],label+'SIDECAR_JOIN')
                    check(len(calls)==(1 if family=='vision' else 4) and all(calls) and sum(sum(v.values()) for v in calls)==len(events)==n,label+'CALL_COVERAGE')
                    check(all(set(v)==set(side.get('sites',[])) for v in calls),label+'DISCOVERED_SITE_COVERAGE')
                    common_flags=('eligible','applied','consumed','restored')
                    quant_flags=('same_stream_completed','original_execution_verified','output_forwarded_to_model')
                    vision_flags=('actual_conv_recomputed','original_geometry_preserved','readonly_inputs_weights_unchanged','native_return_identity')
                    flags=common_flags+(vision_flags if family=='vision' else quant_flags)
                    check(all(e.get('request_ids')==[request['request_id']] and all(e.get(k) is True for k in flags) and e.get('failed') is False and bool(e.get('consumer_operator')) and (family=='vision' or e.get('consumer_operator')=='npu::npu_quant_matmul') and len(e.get('before_sha256',''))==64 and e['before_sha256']==e.get('restored_sha256') for e in events),label+'CONSUMER_AND_BYTES')
                    check(sum(e.get('changed',0) for e in events)==c.get('changed') and all(e.get('changed') in (0,1) for e in events),label+'CHANGED_CALL_COUNTS')
                    input_fields=('replacement_input_sha256','replacement_weight_sha256') if family=='vision' else ('quantized_sha256','effective_scale_sha256')
                    check(all(e.get('paired_output') and all(len(e.get(k,''))==64 for k in input_fields) for e in events),label+'THREE_LEVEL_EVIDENCE')
                    check(any(e.get('paired_output',{}).get('changed_elements',0)>0 for e in events),label+'QMM_OUTPUT_EFFECT')
                    summary.append(dict(mechanism=name,owner=s['owner'],rank=rank,coverage=c,
                        changed_elements=sum(e.get('changed_elements',0) for e in events),
                        fault_normal_ratio=s['fault']['seconds']/s['normal']['seconds']))
    check(bool(workers) and all(w and w==workers[0] for w in workers),'SAME_WORKER_GROUP')
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),summary=summary,
        report_sha256=hashlib.sha256(raw).hexdigest(),source_manifest_sha256=data.get('source_manifest_sha256'),
        combination='BLUE_A2_QWEN38_W8A8_026_TP2',qualification_granted=False,
        scope='DEVELOPMENT_WAVE_ONLY_FINAL_IDENTITY_REGRESSION_REQUIRED')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--family',choices=('quant','vision'),default='quant');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=review(a.root,a.family)
    with a.output.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2));raise SystemExit(result['status']!='PASSED')
