"""Fixed-reference scoring for PLAN-v1, using actual gathered logits RPCs."""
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
    output = await validation._run(phase, plan, control)
    if references is None:return output
    if phase == 'fault' and output['nonfinite']:
        output['nll_status']='UNDEFINED_NONFINITE_LOGITS'
        return output
    actual = output.get('reference') or []
    joined = request_join(output, plan['endpoint'])
    rows = []
    for position in range(max(len(r['tokens']) for r in references)):
        source, source_ids, target = output, joined, position
        matching = len(actual) == len(references) and all(
            a['prompt'] == r['prompt'] and len(a['tokens']) > position and a['tokens'][:position] == r['tokens'][:position]
            for a,r in zip(actual,references))
        if not matching and not output['nonfinite']:
            if plan['endpoint'] == 'chat':
                if phase == 'fault':
                    output['nll_status']='P3_VISUAL_FIXED_PREFIX_REPLAY_REQUIRED'
                    return output
                raise ValueError('P3_VISUAL_FIXED_PREFIX_REPLAY_REQUIRED')
            replay = copy.deepcopy(plan)
            data = replay['request']
            # B8 retains all eight inputs, order and companions at every step.
            prompts = [r['prompt'] + r['tokens'][:position] for r in references]
            data['prompt'] = prompts if len(prompts)>1 else prompts[0]
            data['add_special_tokens'] = False
            data['max_tokens'] = 1
            source = await validation._run(phase+'-fixed-prefix-'+str(position), replay, control)
            source_ids = request_join(source, 'completion');target = 0
            output['request_ids'] = sorted(set(output['request_ids']) | set(source['request_ids']))
            output.setdefault('fixed_prefix_replays', []).append(source)
            if source['nonfinite']:
                raise ValueError('P3_NONFINITE_NLL_UNDEFINED')
        for ref in references:
            if position >= len(ref['tokens']):continue
            index = ref['choice_index'];token = ref['tokens'][position]
            ranks = by_rank(await control.bounded_rpc('score', dict(
                request_id=source_ids[index], position=target, token_id=token)), control.members)
            values = []
            for rank in control.members:
                score = ranks[rank]
                if score.get('position') != target or score.get('token_id') != token or score.get('request_id') != source_ids[index]:
                    raise ValueError('P3_SCORE_RESPONSE_JOIN')
                values.append(dict(rank=rank, **{k:score[k] for k in ('status','logprob','logits_sha256')}))
            rows.append(dict(choice_index=index, position=position, token_id=token,
                prefix_sha256=digest(dict(request=plan['request'], choice_index=index,
                    prompt=ref['prompt'], prefix=ref['tokens'][:position])),rank_scores=values))
    output['nll_scores'] = sorted(rows, key=lambda r:(r['choice_index'],r['position']))
    return output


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
        refs = warmup.get('reference')
        if not refs:raise ValueError('P3_WARMUP_REFERENCE_MISSING')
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
    refs = envelope['warmup']['reference']
    return await scored_run(validation,phase,plan,control,refs)
