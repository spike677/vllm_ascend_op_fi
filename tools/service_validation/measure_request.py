"""Read the original isolated score protocol. No launch or control entry points."""
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

OUT = Path('/evidence')
BASE = os.environ['DCAT_TEST_URL']
V41 = os.environ['DCAT_SERVICE_PROFILE'] == 'v41-tp2-ep2'
OPERATION = json.loads(Path('/trial/profile.json').read_bytes()).get('operation')
ATTENTION_TRACE = Path('/trial/attention_survey.py').is_file()
PLAIN = OPERATION in ('plain','multi-plain')
ROLES = OPERATION in ('roles','roles-measure','roles-long','roles-long-measure','roles-load','roles-long-load')
MEASURE = OPERATION in ('multi-measure','roles-measure','roles-long-measure')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(label, result):
    with (OUT/(label+'.json')).open('x') as w:
        json.dump(result, w, indent=2, sort_keys=True, ensure_ascii=False)
    print(label, flush=True)


def request_json(path, body):
    return urllib.request.Request(BASE+path, data=json.dumps(body).encode('utf-8'),
                                  headers={'Content-Type': 'application/json'}, method='POST')


# Sampling a nonfinite token can mask an effect. Use token IDs for all three phases of the output proxy.
# Q4 captures logits separately. V4.1 adds distinct scored OFF controls.
RANGE_CONTROL = Path('/trial/range_plain.py').is_file() and PLAIN
TOKEN_ONLY_OUTPUT = RANGE_CONTROL
if ROLES:
    if __package__:
        from .service_trial21 import OUTPUT_BUILDS, RANGE_BUILDS, RANGE_NAME, OUTPUT_NAME
    else:
        from service_trial21 import OUTPUT_BUILDS, RANGE_BUILDS, RANGE_NAME, OUTPUT_NAME
    trial_wheel = json.loads(Path('/trial/build.json').read_bytes())['sha256']
    TOKEN_ONLY_OUTPUT = trial_wheel in (*OUTPUT_BUILDS,*RANGE_BUILDS)
    TOKEN_ONLY_NAME = RANGE_NAME if trial_wheel in RANGE_BUILDS else OUTPUT_NAME


SEPARATE_OFF_SCORES=V41 and OPERATION=='roles-measure' and TOKEN_ONLY_OUTPUT


def completion(prompts, n, *, off_scores=False):
    body = dict(model='acceptance', prompt=prompts, temperature=0, seed=42, max_tokens=n,
                logprobs=5, return_token_ids=True, ignore_eos=True)
    if V41:
        body.update(model='micro41', prompt=prompts[0] if len(prompts)==1 else prompts)
        if MEASURE and (not SEPARATE_OFF_SCORES or off_scores):
            # Ask for the sampled token's score even when skip_tokenizer_init is set.
            # Never substitute a top candidate for a missing reference score.
            body.update(logprobs=1, return_tokens_as_token_ids=True)
        else:
            body.pop('logprobs')
    elif TOKEN_ONLY_OUTPUT:
        body.pop('logprobs')
    return body


SEEDED_CONTROL=Path('/trial/sampling_plain.py').is_file()
RANDOM_TRIAL = False
if ROLES or SEEDED_CONTROL:
    if __package__:
        from .service_trial21 import SAMPLING_WHEEL
    else:
        from service_trial21 import SAMPLING_WHEEL
    RANDOM_TRIAL = json.loads(Path('/trial/build.json').read_bytes())['sha256'] == SAMPLING_WHEEL


def trial_request(prompts, n, sampling):
    body = completion(prompts, n)
    if sampling:
        check(RANDOM_TRIAL,'RANDOM_TRIAL_SCOPE')
        body['temperature'] = 0.8
    return body


def infer(label, prompts, n=4, *, control_salt=None, sampling=False):
    if SEPARATE_OFF_SCORES and label in ('score-base','score-restored'):
        check(not sampling and control_salt is None,'OFF_SCORE_SCOPE')
        body=completion(prompts,n,off_scores=True)
    else:
        body=trial_request(prompts,n,sampling)
    check(not sampling or control_salt is None,'RANDOM_CACHE_SALT')
    if control_salt is not None:
        check(not V41 and ((PLAIN and Path('/trial/role-control.json').is_file()) or
                           (ATTENTION_TRACE and MEASURE and label.startswith('survey-'))),'CONTROL_SALT')
        body['cache_salt']=control_salt
    t = time.monotonic()
    try:
        with urllib.request.urlopen(request_json('/v1/completions', body), timeout=600 if label in ('warm-up', 'base') else 180) as reply:
            raw = reply.read()
    except urllib.error.HTTPError as exc:
        (OUT/(label+'-http.txt')).write_bytes(exc.read())
        raise
    (OUT/(label+'.raw')).write_bytes(raw)
    answer = json.loads(raw)
    ordered = sorted(answer['choices'], key=lambda x: x['index'])
    check([x['index'] for x in ordered] == list(range(len(prompts))), label+' INDEX')
    cached = (answer['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')
    result = dict(tokens=[c.get('token_ids') or c['logprobs']['tokens'] for c in ordered],
                  cached=cached, duration=time.monotonic()-t, started=t, ended=time.monotonic(),
                  text=[c['text'] for c in ordered], prompts=prompts)
    if V41 and MEASURE:
        # Keep the wire response unchanged, including null or non-finite scores.
        # Presence alone says nothing about the reference token after divergence.
        result['score_request'] = dict(logprobs=body.get('logprobs'),
            token_ids=body.get('return_tokens_as_token_ids',False),
            returned=[len((c.get('logprobs') or {}).get('token_logprobs') or []) for c in ordered])
    if control_salt is not None:
        result['cache_salt']=control_salt
    if RANDOM_TRIAL:
        result['sampling']={k:body[k] for k in ('temperature','seed','ignore_eos')}
    save(label, result)
    check(all(len(row) == n for row in result['tokens']), label+' TOKENS')
    return result
