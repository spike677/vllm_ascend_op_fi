"""Fail-closed answer-anomaly gate; never starts a collector."""
def review(report):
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
    return {'msprobe_allowed':bool(anomalies) and not issues,'issues':issues,'answer_anomaly_indices':anomalies,
            'note':'Candidate wrong answers require human semantic review; formatting-only differences are not enough.'}

if __name__=='__main__':
    import json,sys
    print(json.dumps(review(json.load(open(sys.argv[1],encoding='utf-8'))),indent=2))
