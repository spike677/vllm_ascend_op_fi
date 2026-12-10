"""Independent pre-injection observations for PLAN-v1.1."""
import asyncio
import copy
import re
from .b3_inject_proof import by_rank, clean_audit
from .b3_window_recovery import digest, calibrate, assess


def reference_from(body, endpoint):
    refs = []
    for choice in sorted(body.get('choices', []), key=lambda c:c['index']):
        tokens = choice.get('token_ids')
        prompt = choice.get('prompt_token_ids') if endpoint == 'completion' else body.get('prompt_token_ids')
        if not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError('P3_REFERENCE_TOKEN_IDS_REQUIRED')
        if not prompt or any(type(t) is not int or t < 0 for t in prompt):
            raise ValueError('P3_REFERENCE_PROMPT_IDS_REQUIRED')
        refs.append(dict(choice_index=choice['index'], prompt=prompt, tokens=tokens))
    if not refs or [r['choice_index'] for r in refs] != list(range(len(refs))):
        raise ValueError('P3_REFERENCE_CHOICE_COVERAGE')
    return refs


def request_join(result, endpoint):
    # _run has already checked every rank, nonce and choice against the API body.
    ids = result['request_ids']
    if endpoint == 'chat':
        if len(ids) != 1:raise ValueError('P3_CHAT_REQUEST_JOIN')
        return {0:ids[0]}
    joined = {}
    for rid in ids:
        match = re.search(r'-(0|[1-9][0-9]*)(?:-[0-9a-f]{8})?$', rid)
        if not match:raise ValueError('P3_SCORE_REQUEST_JOIN')
        index = int(match.group(1))
        if index in joined:raise ValueError('P3_SCORE_REQUEST_DUPLICATE')
        joined[index] = rid
    return joined


async def scored_run(validation, phase, plan, control, references):
    # Each preceding result has already returned its complete per-worker hashes.
    # Release only measurement tensors before a fresh independent request; retain
    # observation records and injection proof/state. Keep the 32 MiB worker cap.
    await control.set_measurement(True)
    return await validation._run(phase,plan,control)


def identity(plan, control):
    return digest(dict(plan=plan, members=list(control.members), workers=[dict(
        rank=r['rank'], boot_id=r['value']['boot_id']) for r in control.catalogue]))


async def baseline(validation, plan, control):
    key = identity(plan, control)
    cache = validation.window_calibrations
    if key in cache:return copy.deepcopy(cache[key]['baselines'][0]), cache[key]
    # A failed calibration is never retried on this process with a new sample.
    if key in validation.window_calibration_errors:
        raise ValueError(validation.window_calibration_errors[key])
    try:
        clean_audit(await control.bounded_rpc('audit', {}), control.members)
        warmup = await asyncio.wait_for(scored_run(validation,'warmup',plan,control,None),plan['timeout_seconds'])
        refs = None
        rounds = []
        for i in range(3):
            value = await asyncio.wait_for(scored_run(validation,'baseline-'+str(i+1),plan,control,refs),plan['timeout_seconds'])
            clean_audit(await control.bounded_rpc('audit', {}),control.members)
            rounds.append(value)
        value = calibrate(warmup,rounds,key,control.members)
        cache[key] = value
        return copy.deepcopy(rounds[0]), value
    except (Exception,asyncio.CancelledError) as error:
        validation.window_calibration_errors[key] = str(error) or type(error).__name__
        validation.window_calibration_originals[key] = dict(warmup=locals().get('warmup'),rounds=locals().get('rounds',[]))
        raise


async def run(validation, phase, plan, control):
    key = identity(plan,control)
    if key not in validation.window_calibrations:
        raise ValueError('P3_WINDOW_CALIBRATION_REQUIRED')
    envelope = validation.window_calibrations[key]
    refs = None
    return await scored_run(validation,phase,plan,control,refs)
