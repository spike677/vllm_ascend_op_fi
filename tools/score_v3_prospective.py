"""Score frozen v3 rows only against explicitly reviewed, same-granularity outcomes."""
from collections import Counter

OUTCOMES={'PASSED','REFUSED_BEFORE_ARM','FAILED','UNRESOLVED'}
CAUSES={'predictor_rule','component_specification','adapter_defect','environment_difference','not_yet_attributed'}


def score(prediction,observations):
    assert prediction['status']=='FROZEN_PROSPECTIVE_V3','PREDICTION_NOT_FROZEN'
    expected={r['internal_name']:r for r in prediction['rows']}
    assert len(expected)==len(prediction['rows']),'DUPLICATE_PREDICTION'
    actual={}
    for row in observations:
        name=row['internal_name']
        assert name in expected and name not in actual,'OBSERVATION_NAME_OR_DUPLICATE'
        assert row['model']==prediction['model'] and row['image']==prediction['image'],'ENVIRONMENT_JOIN'
        assert row['model_config_sha256']==prediction['identity']['model_config_sha256'],'MODEL_CONFIG_CHANGED'
        assert row['status'] in OUTCOMES and row['reviewed'] is True,'UNREVIEWED_OUTCOME'
        assert type(row['receipt_sha256']) is str and len(row['receipt_sha256'])==64,'RECEIPT_SHA_REQUIRED'
        if row['status']=='PASSED':
            assert row.get('injection_proven') and row.get('recovery_proven') and row.get('all_workers_proven'),'PARTIAL_PASS'
        if row['status']=='REFUSED_BEFORE_ARM':
            assert row.get('unchanged_before_arm') and row.get('all_workers_proven'),'PARTIAL_REFUSAL'
        actual[name]=row
    counts=Counter();rows=[]
    for name,pred in expected.items():
        obs=actual.get(name);outcome=obs['status'] if obs else 'NOT_OBSERVED'
        agreement=None;difference=None
        if outcome=='PASSED':
            agreement=pred['state']=='EXPECTED_OPEN'
            if not agreement:difference='PREDICTED_CLOSED_BUT_VALIDATED_OPEN'
        elif outcome=='REFUSED_BEFORE_ARM':
            agreement=pred['state']=='EXPECTED_CLOSED'
            if not agreement:difference='PREDICTED_OPEN_BUT_REFUSED'
        elif outcome=='FAILED' and pred['state']=='EXPECTED_OPEN':
            agreement=False;difference='PREDICTED_OPEN_BUT_VALIDATION_FAILED'
        if agreement is not None:counts['decided']+=1;counts['matched']+=int(agreement)
        if obs:counts['observed']+=1
        counts[outcome]+=1
        if difference:
            counts[difference]+=1
            cause=obs.get('cause','not_yet_attributed');assert cause in CAUSES,'INVALID_ATTRIBUTION'
        else:cause=None
        rows.append(dict(internal_name=name,public_name=pred['public_name'],prediction=pred['state'],
            outcome=outcome,agreement=agreement,difference=difference,cause=cause,
            receipt_sha256=obs.get('receipt_sha256') if obs else None))
    total=len(expected)
    return dict(model=prediction['model'],image=prediction['image'],total=total,counts=dict(counts),
        same_granularity_agreement=counts['matched']/counts['decided'] if counts['decided'] else None,
        decision_coverage=counts['decided']/total if total else 0,
        observed_coverage=counts['observed']/total if total else 0,rows=rows,
        qualification_granted=False,gate_only_catalogue_rows_not_scored=True)
