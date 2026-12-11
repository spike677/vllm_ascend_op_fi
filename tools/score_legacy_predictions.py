"""Score original v1/v2 without treating UNKNOWN as a negative prediction."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from score_v3_history import summarize


def expected(row):
    conditions=row['conditions']
    states=[v['state'] for v in conditions.values()]
    assert len(states)==5,'FIVE_CONDITIONS_REQUIRED'
    gate=row['static_gate']
    if all(s=='MATCHED' for s in states):
        assert gate['eligible_for_role_trial'] is True,'LEGACY_GATE_CONTRADICTION'
        return 'EXPECTED_OPEN'
    # Historical NOT_OPEN includes absence of evidence. Do not reinterpret it
    # as a prediction that the implementation cannot work.
    assert not gate['eligible_for_role_trial'],'LEGACY_GATE_CONTRADICTION'
    assert set(states)<={'MATCHED','UNKNOWN'},'UNREVIEWED_LEGACY_CONDITION_STATE'
    return 'UNKNOWN'


def score(legacy,current,observations):
    assert legacy['prediction_frozen_before_new_runtime_results'] is True,'LEGACY_NOT_FROZEN'
    assert legacy['id'].startswith(current['model']+'-'+current['image']+'-'),'LEGACY_MODEL_OR_IMAGE'
    assert legacy['model_deployment_config_sha256']==current['identity']['model_config_sha256'],'LEGACY_CONFIG_CHANGED'
    assert {r['internal_name'] for r in legacy['faults']}=={r['internal_name'] for r in current['rows']},'LEGACY_GRANULARITY_CHANGED'
    for o in observations:
        assert o['image_digest']==legacy['image_digest'],'LEGACY_IMAGE_CHANGED'
    # Reuse strict observation verification and chronological selection.
    validated=summarize(current,observations)
    rows={r['internal_name']:r for r in legacy['faults']}
    predictions={name:expected(row) for name,row in rows.items()}
    results={}
    for phase in ('first_attempt','latest_reviewed_attempt'):
        counts=Counter();out=[]
        for v3row in validated[phase]['rows']:
            name=v3row['internal_name'];prediction=predictions[name];outcome=v3row['outcome'];agreement=None;difference=None
            if prediction!='UNKNOWN':
                if outcome=='PASSED':agreement=prediction=='EXPECTED_OPEN'
                elif outcome=='REFUSED_BEFORE_ARM':agreement=prediction=='EXPECTED_CLOSED'
                elif outcome=='FAILED' and prediction=='EXPECTED_OPEN':agreement=False
                if agreement is False:difference='PREDICTED_OPEN_BUT_NOT_VALIDATED' if prediction=='EXPECTED_OPEN' else 'PREDICTED_CLOSED_BUT_VALIDATED_OPEN'
            counts[prediction]+=1;counts[outcome]+=1
            if outcome!='NOT_OBSERVED':counts['observed']+=1
            if agreement is not None:counts['decided']+=1;counts['matched']+=int(agreement)
            if difference:counts[difference]+=1
            out.append(dict(internal_name=name,public_name=rows[name]['public_name'],prediction=prediction,outcome=outcome,agreement=agreement,difference=difference,receipt_sha256=v3row['receipt_sha256']))
        total=len(rows)
        results[phase]=dict(total=total,counts=dict(counts),same_granularity_agreement=counts['matched']/counts['decided'] if counts['decided'] else None,decision_coverage=counts['decided']/total,observed_coverage=counts['observed']/total,rows=out)
    return dict(schema='dcat.legacy-prospective-score.v1',legacy_id=legacy['id'],legacy_schema=legacy['schema'],**results,qualification_granted=False,unknown_not_counted_as_closed=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('legacy');p.add_argument('current');p.add_argument('output');p.add_argument('observations',nargs='+');a=p.parse_args()
    rows=[]
    for f in a.observations:rows.extend(json.loads(Path(f).read_bytes()))
    result=score(json.loads(Path(a.legacy).read_bytes()),json.loads(Path(a.current).read_bytes()),rows)
    result['input_sha256']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [a.legacy,a.current]+a.observations}
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:{n:v[n] for n in ('counts','same_granularity_agreement','decision_coverage','observed_coverage')} for k,v in result.items() if k in ('first_attempt','latest_reviewed_attempt')}))
