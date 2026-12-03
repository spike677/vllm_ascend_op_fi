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
    groups={
        'approved_act':{'3.act_fn_output_fp16_round':('approved','act_fn_output_fp16_round')},
        'approved':{'3.act_fn_output_fp16_round':('approved','act_fn_output_fp16_round'),'10.qmm_pertoken_scale_gain':('approved','qmm_pertoken_scale_gain'),'11.faulty_requant_half':('approved','faulty_requant_half')},
        'approved_vision':{'32.conv3d_input_e4m3range_fakequant':('vision','input_e4m3range')},
        'approved_requant':{'11.faulty_requant_half':('approved','faulty_requant_half')},
        'approved_scale':{'10.qmm_pertoken_scale_gain':('approved','qmm_pertoken_scale_gain')},
        'quant':{'external.quant_result_saturation':('quant','saturation'),'external.row37_rounding_trunc':('quant','rounding_trunc')},
        'vision':{'external.conv3d_compute_downcast':('vision','compute_fp16')},
        'module':{'external.module_input_gain':('module','input_gain'),'external.row19_bf16_reverse_splitk':('reverse','splitk4_bf16')},
        'reverse':{'external.row19_bf16_reverse_splitk':('reverse','splitk4_bf16')},
        'outputs':{'external.mlp_output_rows':('module','mlp_rows'),'external.row19_bf16_reverse_splitk':('reverse','splitk4_bf16')},
        'visual_more':{'external.conv3d_internal_recompute':('vision','compute_fp16'),'external.conv3d_output_gain':('vision','output_gain')},
        'conv20':{name:('vision',name) for name in ('20.operator_input_precision_transform','20.operator_input_precision_transform.bits4','20.operator_input_precision_transform.bits2','20.operator_input_precision_transform.to_fp16')},
        'sampling':{'external.row24_exponential_noise':('sampler','odd_noise_x2')},
    }
    if family not in groups:raise ValueError('REVIEW_FAMILY_UNKNOWN')
    expected=groups[family]
    check({i.get('mechanism') for i in data.get('mechanisms',[])}==set(expected),'MECHANISM_SET')
    for item in data.get('mechanisms',[]):
        name=item['mechanism'];spec=expected.get(name)
        if spec is None:continue
        site_family,variant=spec
        prefix=name+':'
        check(item.get('status') in ('TWO_OWNERS_PENDING_REVIEW','TWO_OWNERS_EFFECT_NOT_OBSERVED'),prefix+'ITEM_INCOMPLETE')
        check(item.get('missing_permit',{}).get('exit_code')==4,prefix+'MISSING_PERMIT')
        check(audit(item.get('negative_audit',[])),prefix+'NEGATIVE_RESOURCES')
        scopes=item.get('scopes',[])
        check(len(scopes)==2,prefix+'TWO_OWNERS')
        check(len({s.get('owner') for s in scopes})==2 and all(s.get('owner') for s in scopes),prefix+'OWNER_IDENTITIES')
        sides={}
        for rank in (0,1):
            path=root/(site_family+'-'+variant+'-rank'+str(rank)+'.jsonl')
            sides[rank]=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            scope_owners={s.get('owner') for s in scopes}
            extra=[s for s in sides[rank] if s.get('owner') not in scope_owners]
            if extra:
                smoke=item.get('dcat_smoke',{})
                documented=(smoke.get('status')=='PASSED' and smoke.get('mechanism')==name
                    and smoke.get('owner') not in scope_owners and bool(smoke.get('owner'))
                    and audit(smoke.get('audit',[])) and len(extra)==1
                    and extra[0].get('owner')==smoke['owner'] and extra[0].get('rank')==rank
                    and extra[0].get('resources_zero') is True)
                check(documented,prefix+'UNDOCUMENTED_EXTRA_SIDECAR_RANK_'+str(rank))
                if documented:sides[rank]=[s for s in sides[rank] if s.get('owner') in scope_owners]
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
            check({r.get('rank') for r in changes}=={0,1} and all(len(r.get('positions',[]))==4 and (site_family=='sampler' or any(p.get('probability_values_changed') for p in r['positions'])) for r in changes),label+'FINAL_PROBABILITY_EFFECT')
            for request in requests:
                check({r.get('rank') for r in request.get('ranks',[])}=={0,1},label+'REQUEST_RANKS')
                for r in request.get('ranks',[]):
                    rank=r['rank'];c=r.get('coverage',{});n=c.get('observed',0);eligible=c.get('eligible',0)
                    check(n>=eligible>0 and all(c.get(k)==eligible for k in ('attempted','applied','consumed','restored')) and c.get('failed')==0 and 0<=c.get('changed',-1)<=eligible,label+'COUNTS_'+str(rank))
                    check(r.get('request_id')==request.get('request_id') and r.get('completed') and r.get('bytes_restored') and r.get('observed_model_steps')==4,label+'REQUEST_COMPLETION')
                    if rank not in sides or len(sides[rank])<=index:continue
                    side=sides[rank][index];events=side.get('events',[]);calls=side.get('forward_calls',[])
                    check(side.get('rank')==rank and side.get('owner')==s.get('owner') and side.get('resources_zero') and side.get('uncovered')==[],label+'SIDECAR_JOIN')
                    check(len(calls)==(1 if site_family=='vision' else 4) and all(calls) and sum(sum(v.values()) for v in calls)==len(events)==n,label+'CALL_COVERAGE')
                    check(all(set(v)==set(side.get('sites',[])) for v in calls),label+'DISCOVERED_SITE_COVERAGE')
                    skipped=[e for e in events if e.get('eligible') is False]
                    check(all(e.get('reason') and not any(e.get(k) for k in ('applied','consumed','restored','failed')) for e in skipped),label+'INAPPLICABLE_REASONS')
                    events=[e for e in events if e.get('eligible') is True]
                    check(len(events)==eligible,label+'ELIGIBLE_EVENT_JOIN')
                    common_flags=('eligible','applied','consumed','restored')
                    quant_flags=('same_stream_completed','original_execution_verified','output_forwarded_to_model')
                    vision_flags=('actual_conv_recomputed','original_geometry_preserved','readonly_inputs_weights_unchanged','native_return_identity')
                    extra=quant_flags if site_family=='quant' else ()
                    if site_family=='vision':extra=vision_flags if (variant=='compute_fp16' or variant.startswith('20.')) else ('native_return_identity','readonly_inputs_weights_unchanged')
                    if site_family=='approved':extra=('reference_cpu_exact','same_stream_completed','original_operands_unchanged','output_forwarded_to_model')
                    if variant=='input_e4m3range':extra=vision_flags+('reference_cpu_exact',)
                    if site_family=='reverse':extra=('full_range_control_exact','non_target_elements_untouched')
                    if variant=='input_gain':extra=('actual_dynamic_quant_pair','whole_input_restored','paired_non_target_rows_exact')
                    if variant=='mlp_rows':extra=('native_return_identity','non_target_rows_unchanged')
                    flags=common_flags+extra
                    required_consumer={'quant':'npu::npu_quant_matmul','approved':'npu::npu_quant_matmul','sampler':'aten.div_.Tensor'}.get(site_family)
                    if variant=='input_gain':required_consumer='npu::npu_dynamic_quant'
                    check(all(e.get('request_ids')==[request['request_id']] and all(e.get(k) is True for k in flags) and e.get('failed') is False and bool(e.get('consumer_operator')) and (required_consumer is None or e.get('consumer_operator')==required_consumer) and len(e.get('before_sha256',''))==64 and e['before_sha256']==e.get('restored_sha256') for e in events),label+'CONSUMER_AND_BYTES')
                    check(sum(e.get('changed',0) for e in events)==c.get('changed') and all(e.get('changed') in (0,1) for e in events),label+'CHANGED_CALL_COUNTS')
                    input_fields=('quantized_sha256','effective_scale_sha256') if site_family=='quant' else ('before_sha256',)
                    if site_family=='vision' and (variant=='compute_fp16' or variant.startswith('20.')):input_fields=('replacement_input_sha256','replacement_weight_sha256')
                    if variant=='qmm_pertoken_scale_gain':input_fields=('private_scale_sha256',)
                    elif site_family=='approved':input_fields=('modified_input_sha256','original_input_sha256')
                    if variant=='input_gain':input_fields=('actual_quant_input_sha256','control_input_sha256')
                    if site_family=='sampler':input_fields=('model_probability_sha256','sampling_score_sha256')
                    check(all(e.get('paired_output') and all(len(e.get(k,''))==64 for k in input_fields) for e in events),label+'THREE_LEVEL_EVIDENCE')
                    def effect(e):
                        p=e.get('paired_output',{})
                        return any(p.get(k,{}).get('changed_elements',0)>0 for k in ('quantized','scale')) if variant=='input_gain' else p.get('changed_elements',0)>0
                    check(any(effect(e) for e in events),label+'PAIRED_OUTPUT_EFFECT')
                    if site_family=='sampler':
                        check(all(e.get('sampling_score_is_probability') is False for e in events),label+'SCORE_NOT_PROBABILITY')
                    summary.append(dict(mechanism=name,owner=s['owner'],rank=rank,coverage=c,
                        changed_elements=sum(e.get('changed_elements',0) for e in events),
                        fault_normal_ratio=s['fault']['seconds']/s['normal']['seconds']))
            if site_family=='sampler':
                status=s.get('greedy_status',{});greedy=status.get('requests',[])
                check(bool(s.get('greedy_negative')) and len(greedy)==2,label+'GREEDY_NEGATIVE_PRESENT')
                check(any({r.get('rank') for r in row.get('ranks',[])}=={0,1} and all(
                    r.get('status')=='NOT_INJECTED' and 'EXTERNAL_SAMPLER_POSITIVE_TEMPERATURE_REQUIRED' in r.get('reasons',[])
                    and r.get('completed') and r.get('bytes_restored') and all(v==0 for v in r.get('coverage',{}).values())
                    for r in row['ranks']) for row in greedy),label+'GREEDY_EXPLICIT_REFUSAL')
    check(bool(workers) and all(w and w==workers[0] for w in workers),'SAME_WORKER_GROUP')
    # A later mechanism can fail after an earlier one has completed both owners,
    # OFF/health and zero-resource audit. Retain that bounded development result;
    # the enclosing run still fails and cannot become final qualification.
    global_issues=[i for i in issues if ':' not in i and i!='RUN_INCOMPLETE']
    mechanism_results={}
    for name in expected:
        local=sorted(set(global_issues+[i for i in issues if i.startswith(name+':')]))
        if not any(i.get('mechanism')==name for i in data.get('mechanisms',[])):local.append('MECHANISM_MISSING')
        mechanism_results[name]=dict(status='PASSED' if not local else 'NOT_PASSED',issues=local,
            qualification_granted=False,scope='DEVELOPMENT_ONLY')
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),summary=summary,
        mechanism_results=mechanism_results,
        report_sha256=hashlib.sha256(raw).hexdigest(),source_manifest_sha256=data.get('source_manifest_sha256'),
        combination='BLUE_A2_QWEN38_W8A8_026_TP2',qualification_granted=False,
        scope='DEVELOPMENT_WAVE_ONLY_FINAL_IDENTITY_REGRESSION_REQUIRED')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--family',choices=('quant','vision','module','reverse','outputs','visual_more','conv20','sampling','approved','approved_vision','approved_requant','approved_scale','approved_act'),default='quant');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=review(a.root,a.family)
    with a.output.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2));raise SystemExit(result['status']!='PASSED')
