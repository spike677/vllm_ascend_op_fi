"""Two-tier capture gate. Logits fallback requires explicit caller opt-in."""
def review(report, *, allow_logits_fallback=False):
    runs={r['stage']:r for r in report.get('runs',[])}
    labels=('baseline','baseline_repeat','fault','fault_repeat','recovery')
    issues=[]
    if not all(k in runs for k in labels):
        return {'msprobe_allowed':False,'issues':['INCOMPLETE_RUNS'],'answer_anomaly_indices':[]}
    b,b2,f,f2,recovery=(runs[k] for k in labels)
    for label in labels:
        row=runs[label];ranks=row.get('ranks',[])
        if sorted(r.get('rank') for r in ranks)!=[0,1]:issues.append(label+':EXPECTED_RANKS')
        if len(row.get('outputs',[]))!=8 or len(row.get('correct',[]))!=8:issues.append(label+':EXPECTED_REQUESTS')
        for rank in ranks:
            if not rank.get('logits') or any(not x.get('finite') or not x.get('hidden_finite') for x in rank['logits']):issues.append(label+':NONFINITE_OR_MISSING_LOGITS')
            native=(rank.get('hit') or {}).get('native',{})
            expected=1 if label.startswith('fault') else 0
            if any(native.get(k)!=v for k,v in {'prepare_hits':1,'execute_hits':1,'fault_executions':expected,'api_version':2,'prepare_errors':0,'execution_errors':0}.items()):issues.append(label+':NATIVE_HIT_UNPROVEN')
    def signatures(row):return {r['rank']:r.get('logits') for r in row['ranks']}
    if signatures(b)!=signatures(b2):issues.append('BASELINE_NOT_EXACT')
    if signatures(b)!=signatures(recovery):issues.append('RECOVERY_NOT_EXACT')
    if signatures(f)!=signatures(f2):issues.append('FAULT_NOT_REPEATABLE')
    anomalies=[]
    if not issues:
        for i in range(8):
            if (b['correct'][i] and b2['correct'][i] and recovery['correct'][i]
                and not f['correct'][i] and not f2['correct'][i]
                and f['outputs'][i]['text']==f2['outputs'][i]['text']
                and all(r['outputs'][i].get('finish_reason')=='stop' for r in (b,b2,f,f2,recovery))):
                anomalies.append(i)
    logits_ranks=[]
    if not issues:
        # Conservative alignment: identical generated tokens for each input, equal
        # step counts, and identical actual input/context at the selected call.
        same_tokens=all(x.get('token_ids') is not None and x.get('token_ids')==y.get('token_ids')
                        for x,y in zip(b['outputs'],f['outputs']))
        healthy={r['rank']:r for r in b['ranks']}
        for r in f['ranks']:
            h=healthy[r['rank']];hc=h['hit'].get('contract');fc=r['hit'].get('contract')
            if (same_tokens and hc and hc==fc and len(h['logits'])==len(r['logits'])
                and h['hit'].get('qmm_output_sha256') and r['hit'].get('qmm_output_sha256')
                and h['hit']['qmm_output_sha256']!=r['hit']['qmm_output_sha256']
                and any(x.get('sha256') and y.get('sha256') and x['sha256']!=y['sha256'] for x,y in zip(h['logits'],r['logits']))):
                logits_ranks.append(r['rank'])
    level=('FINAL_ANSWER_ANOMALY' if anomalies and not issues else
           'LOGITS_CHANGE_ONLY' if allow_logits_fallback and sorted(logits_ranks)==[0,1] and not issues else None)
    return {'msprobe_allowed':level is not None,'criterion_used':level,'allow_logits_fallback':allow_logits_fallback,
            'issues':issues,'answer_anomaly_indices':anomalies,'logits_changed_ranks':logits_ranks,
            'note':'LOGITS_CHANGE_ONLY does not demonstrate degraded final answers. Answer anomalies require semantic review.'}

if __name__=='__main__':
    import json,sys
    print(json.dumps(review(json.load(open(sys.argv[1],encoding='utf-8')),allow_logits_fallback='--allow-logits-fallback' in sys.argv[2:]),indent=2))
