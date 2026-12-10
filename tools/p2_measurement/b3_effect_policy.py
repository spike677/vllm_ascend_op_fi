"""Empirical recovery range for the exact fixed-reference measurement session."""
import hashlib
import json
import math


def reference_key(rows):
    values=[(r['question'],r.get('replica'),r['position'],r['token_id'],r['prefix_sha256']) for r in rows]
    return hashlib.sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()


def profile(rows,healthy_nll,identity):
    if len(healthy_nll)<3 or any(type(v) not in (int,float) or not math.isfinite(v) for v in healthy_nll):
        raise ValueError('B3_EFFECT_HEALTHY_PROFILE_INCOMPLETE')
    return dict(schema='dcat.effect-healthy-range.v1',reference_sha256=reference_key(rows),identity=identity,
        healthy_nll=list(healthy_nll),scope='same boot, same fixed references, observed healthy runs',
        interpretation='observed range only; not a statistical guarantee or qualification')


def assess(rows,baseline_nll,restored_nll,record):
    if record.get('schema')!='dcat.effect-healthy-range.v1' or record.get('reference_sha256')!=reference_key(rows):
        raise ValueError('B3_EFFECT_HEALTHY_PROFILE_REFERENCE_MISMATCH')
    values=record.get('healthy_nll',[])
    profile(rows,values,record.get('identity'))
    if baseline_nll not in values:raise ValueError('B3_EFFECT_BASELINE_NOT_IN_PROFILE')
    lo,hi=min(values),max(values)
    finite=restored_nll is not None and math.isfinite(restored_nll)
    return dict(method='observed_healthy_nll_range',within_range=finite and lo<=restored_nll<=hi,
        healthy_samples=len(values),healthy_nll_min=lo,healthy_nll_max=hi,
        restored_delta_nll=restored_nll-baseline_nll if finite else None,
        profile_sha256=hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        limitation=record['interpretation'])
