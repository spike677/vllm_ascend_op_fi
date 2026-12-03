"""Prove local roundtrip changes and their absorption; never grant qualification."""
import argparse,json,hashlib
from pathlib import Path
from review_quant import review


def examine(root):
    root=Path(root);audit=review(root,'approved_act');issues=[]
    for issue in audit['issues']:
        if not issue.endswith((':FINAL_PROBABILITY_EFFECT',':PAIRED_OUTPUT_EFFECT')):issues.append(issue)
    report=json.loads((root/'report.json').read_bytes());items=report.get('mechanisms',[])
    if len(items)!=1:issues.append('SINGLE_ACT3_MECHANISM_REQUIRED')
    for item in items:
        for scope in item.get('scopes',[]):
            warm=scope.get('warmup',[])
            if len(warm)<2 or any(scope.get(k,{}).get('trace')!=warm[-1].get('trace') for k in ('normal','fault','off','health')) or warm[-1].get('trace')!=warm[-2].get('trace'):
                issues.append('REPEATED_FULL_HIDDEN_LOGITS_NOT_EXACT')
    rows=[]
    for rank in (0,1):
        path=root/('approved-act_fn_output_fp16_round-rank'+str(rank)+'.jsonl')
        for line in path.read_text().splitlines() if path.exists() else []:
            data=json.loads(line);events=data['events'];diags=[e.get('roundtrip_diagnostic') for e in events]
            if not diags or any(not isinstance(d,dict) for d in diags):
                issues.append('ROUNDTRIP_DIAGNOSTICS_MISSING');continue
            if any(d.get('cpu_roundtrip_exact') is not True or d.get('changed_in_fp16_normal_range')!=0 or d.get('original_above_fp16_max')!=0 or d.get('produced_nonfinite')!=0 or d.get('changed_below_fp16_normal')!=d.get('changed_finite') for d in diags):
                issues.append('TINY_VALUE_ONLY_EXPLANATION_NOT_PROVEN')
            if any(e.get('dynamic_quant_changed_elements')!=0 or e.get('dynamic_scale_changed_elements')!=0 or e.get('paired_output',{}).get('changed_elements')!=0 for e in events):
                issues.append('QUANT_QMM_ABSORPTION_NOT_EXACT')
            changed=sum(d.get('changed_finite',0) for d in diags)
            if not changed:issues.append('NO_OBSERVED_ROUNDTRIP_CHANGE')
            rows.append(dict(rank=rank,owner=data['owner'],calls=len(events),changed_elements=changed,
                changed_below_fp16_normal=sum(d['changed_below_fp16_normal'] for d in diags),
                changed_in_fp16_normal_range=sum(d['changed_in_fp16_normal_range'] for d in diags),
                examples=[s for d in diags for s in d['samples']][:8],
                dynamic_quant_and_scale_exact=all(e['dynamic_quant_changed_elements']==e['dynamic_scale_changed_elements']==0 for e in events),
                real_qmm_exact=all(e['paired_output']['changed_elements']==0 for e in events)))
    if len(rows)!=4:issues.append('TWO_OWNERS_TWO_RANKS_DIAGNOSTICS_REQUIRED')
    return dict(schema='dcat.act3.e0_review.v1',mechanism='3.act_fn_output_fp16_round',
        status='E0_CAUSE_PROVEN' if not issues else 'NOT_PROVEN',effect_status='E0' if not issues else None,
        formal_pass=False,qualification_granted=False,issues=sorted(set(issues)),rows=rows,
        coverage_review=audit,report_sha256=hashlib.sha256((root/'report.json').read_bytes()).hexdigest(),
        conclusion='Only observed subnormal-range roundtrip changes; actual INT8 Q/scale, QMM, full hidden and logits unchanged' if not issues else None)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=examine(a.root)
    with a.output.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],issues=result['issues'],formal_pass=False)))
    raise SystemExit(result['status']!='E0_CAUSE_PROVEN')
