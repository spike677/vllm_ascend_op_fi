"""Per-request observed NLL range; never a replacement for internal recovery."""
import hashlib,json,math,statistics
BASELINE_ROUNDS=32
CHECK_ROUNDS=3

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def summarize(rows):
    if not rows:raise ValueError('N2_NO_SCORES')
    identities=[];groups={}
    for row in rows:
        key=(row['question'],row.get('replica'),row['position'],row['token_id'],row['prefix_sha256'])
        if key in identities:raise ValueError('N2_DUPLICATE_POSITION')
        identities.append(key)
        group=json.dumps(key[:2],separators=(',',':'))
        score=row['score'];value=score.get('logprob')
        if score.get('status')!='FINITE' or type(value) not in (int,float) or not math.isfinite(value):
            raise ValueError('N2_NONFINITE_NLL_UNDEFINED')
        ranks=row.get('rank_scores',[])
        if sorted(r['rank'] for r in ranks)!=[0,1]:raise ValueError('N2_MISSING_RANK')
        groups.setdefault(group,[]).append(-value)
    return fingerprint(identities),{k:statistics.mean(v) for k,v in groups.items()}

def calibrate(rounds,identity):
    if len(rounds)!=BASELINE_ROUNDS or not identity:raise ValueError('N2_CALIBRATION_INCOMPLETE')
    parsed=[summarize(r) for r in rounds];reference=parsed[0][0]
    if any(k!=reference for k,_ in parsed):raise ValueError('N2_PREFIX_OR_ORDER_CHANGED')
    ranges={}
    for key in parsed[0][1]:
        values=[r[key] for _,r in parsed];center=statistics.median(values)
        ranges[key]=dict(reference_nll=center,min_delta_nll=min(values)-center,max_delta_nll=max(values)-center,healthy_nll=values)
    result=dict(schema='p3.observed-nll-envelope.v1',identity=identity,reference_key=reference,
        rounds=BASELINE_ROUNDS,requests=ranges,interpretation='observed range only; no significance or bitwise restoration claim')
    result['sha256']=fingerprint(result);return result

def assess(rounds,envelope,identity,*,phase,internal_checks_passed):
    if phase not in ('fault','restored','holdout'):raise ValueError('N2_PHASE')
    body={k:v for k,v in envelope.items() if k!='sha256'}
    if fingerprint(body)!=envelope['sha256']:raise ValueError('N2_ENVELOPE_SHA')
    if identity!=envelope['identity']:raise ValueError('N2_IDENTITY_CHANGED')
    if len(rounds)!=CHECK_ROUNDS:raise ValueError('N2_CHECK_ROUNDS_INCOMPLETE')
    if internal_checks_passed is not True:raise ValueError('N2_INTERNAL_PROOF_MISSING')
    parsed=[summarize(r) for r in rounds]
    if any(k!=envelope['reference_key'] for k,_ in parsed):raise ValueError('N2_PREFIX_OR_ORDER_CHANGED')
    results=[]
    for key,limits in envelope['requests'].items():
        deltas=[r[key]-limits['reference_nll'] for _,r in parsed]
        within=all(limits['min_delta_nll']<=v<=limits['max_delta_nll'] for v in deltas)
        outside=all(v>limits['max_delta_nll'] for v in deltas) or all(v<limits['min_delta_nll'] for v in deltas)
        results.append(dict(request=key,delta_nll=deltas,within_range=within,effect_above_observed_noise=outside,
            min_delta_nll=limits['min_delta_nll'],max_delta_nll=limits['max_delta_nll']))
    passed=any(r['effect_above_observed_noise'] for r in results) if phase=='fault' else all(r['within_range'] for r in results)
    return dict(phase=phase,passed=passed,requests=results,envelope_sha256=envelope['sha256'],
        recovery_check='observed_per_request_nll_range',bitwise_restoration_claimed=False,internal_checks_passed=True)
