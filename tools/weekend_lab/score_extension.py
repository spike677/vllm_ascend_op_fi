"""Join archived trial results to the frozen catalog. Missing entries remain visible."""
from prepare import ROOT
from independent_weekend_matrix import P,matrix,sha,json,Counter
def joined(rows, results):
    assert len(set(x['internal_name'] for x in rows))==len(rows)
    by_name={}
    for review in results:
        for row in review['rows']:
            if row['outcome']=='NOT_OBSERVED':continue
            n=row['internal_name']
            assert n not in by_name,('DUPLICATE_FIRST_OUTCOME',n)
            by_name[n]=row
    out=[]
    for expected in rows:
        n=expected['internal_name'];obs=by_name.pop(n,None)
        if obs:assert obs['prediction']==expected['state']
        out.append(obs or dict(internal_name=n,prediction=expected['state'],outcome='NOT_OBSERVED'))
    assert not by_name
    return out

def diagnose(rows):
    assert all(r['prediction']=='EXPECTED_CLOSED' for r in rows)
    hits=[];fail=[];blocked=[];unknown=[];miss=[]
    for r in rows:
        if r['outcome']=='PASSED':
            assert r['consumed'] and r['applied'] and r['reset'] and r['changed']
            hits.append(r['internal_name'])
        elif r['outcome']=='FAILED' and r.get('applied') and r.get('reset'):
            fail.append(r['internal_name'])
        elif r['outcome']=='FAILED' and r.get('applied')==0 and r.get('clean_audit_and_output'):
            miss.append(r['internal_name'])
        elif r['outcome']=='REFUSED_BEFORE_ARM':
            blocked.append(r['internal_name'])
        else:unknown.append(r['internal_name'])
    return dict(false_refusals=hits,failed_after_hit=fail,stopped_before_write=blocked,
                armed_no_write=miss,incomplete=unknown,diagnostic_denominator=len(hits)+len(fail))
def aggregate():
    results={}
    groups={}
    for path in P.glob('*-1212-t*-review.json'):
        v=json.loads(path.read_bytes())
        assert not v['qualification_granted']
        k=v['label'].split('-1212-')[0]
        groups.setdefault(k,[]).append(v)
    for k,all_results in sorted(groups.items()):
        holdout=k=='qwen2-026'
        assert all(v.get('first_attempt',True) for v in all_results)
        pred=P/'holdout-qwen2-026-v4.json' if holdout else P.parent/f'composition-predictions-v3-20261212/{k}.json'
        assert all(r['forecast_sha']==sha(pred) for r in all_results)
        expected=json.loads(pred.read_bytes())['rows']
        if not holdout:
            selected={x['internal_name'] for r in all_results for x in r['rows']}
            expected=[x for x in expected if x['internal_name'] in selected]
        rows=joined(expected,all_results)
        if holdout:
            attribution={
                'generic.activation.nan':('component_specification','NaN propagated before the later targets. Only two input norms showed a new change.'),
                'generic.activation.zero':('component_specification','The 56 MLP outputs already had no remaining change at the zeroing sites.'),
                'b3.row19.accumulation_precision':('adapter_defect','Only gather and alias recorded, no numeric reader after TP transport.'),
                'b3.row40.kv_misdirect.cross_block':('predictor_rule','Missing requirement for a second valid request-owned block. Both ranks reported 112 skipped destinations.'),
                'b3.row26.attention_destination':('predictor_rule','Missing model-specific declaration was not an obstacle to the common FIA to residual consumer.')}
            for r in rows:
                if (r['internal_name'] in attribution and ((r['outcome']=='FAILED' and r['prediction']=='EXPECTED_OPEN')
                    or (r['outcome']=='PASSED' and r['prediction']=='EXPECTED_CLOSED'))):
                    r['cause'],r['attribution_reason']=attribution[r['internal_name']]
        results[k]=dict(counts=Counter(x['outcome'] for x in rows),rows=rows,
                        assessment=matrix(rows) if holdout else diagnose(rows))
    return results
if __name__=='__main__':
    out=aggregate()
    print({k:v['counts'] for k,v in out.items()})
    if out:(P/'weekend-independent-live.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
