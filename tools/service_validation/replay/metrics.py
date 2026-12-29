"""Offline NLL and prefix identity. No dependency on a historical CLI."""
import hashlib
import json
import math


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def token_sha(ids):
    if type(ids) is not list or not ids or any(type(i) is not int or i<0 for i in ids):
        raise ValueError('REFERENCE_TOKEN_IDS_REQUIRED')
    return hashlib.sha256(canonical(ids)).hexdigest()


def metric(rows):
    if not rows:raise ValueError('B3_EFFECT_NO_SCORES')
    if any(r['score']['status']!='FINITE' for r in rows):
        return dict(status='UNDEFINED_NONFINITE_LOGITS',nll=None,ppl=None)
    nll=-sum(r['score']['logprob'] for r in rows)/len(rows)
    return dict(status='FINITE',nll=nll,ppl=math.exp(nll) if nll<709 else None)
