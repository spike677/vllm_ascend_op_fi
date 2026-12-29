"""Verify optional records for one selected sampling position, offline only.

Scope: eager linear text, greedy single choice, one logits row per request,
no draft, no batch sharding. A true API/Worker bridge is required. Request
lengths and display labels are never accepted in its place. No collection,
state change, inference or scheduler equivalence claim is made here.
"""
import math

from .dedicated_review import require
from .paired_text import digest, natural
from .paired_trace import _identity, _scores, _sha, first_difference


def sample(item, step, grant, bridge, batch, columns):
    """Join an audited request registration to the actual sample row and two queried IDs.

    grant is the expected service/worker identity from the independent archive.
    bridge is captured at assignment of external and internal request identities.
    batch is the worker observation with the final, unpadded logits row order.
    columns must use the selected-score convention returned by the API.
    """
    key = _identity(item)
    scores = _scores(item)['content']
    require(natural(step) and step < len(scores) and type(columns) in (list, tuple)
            and len(columns) == len(set(columns)) == 2 and all(natural(i) for i in columns), 'TRACE_TARGET')
    require(all(grant[k] for k in ('run','boot','tp')) and natural(grant['engine'])
            and grant['rank'] in grant['tp'] and len(set(grant['tp'])) == len(grant['tp'])
            and all(natural(r) for r in grant['tp']) and natural(grant['rank'])
            and natural(grant['capacity']) and grant['capacity'] > 0 and natural(grant['generation'])
            and _sha(bridge['owner']) == _sha(grant) == _sha(batch['owner']), 'TRACE_GENERATION')
    ids = batch['request_ids_sha256']
    n = len(ids)
    slots = batch['idx_mapping']
    require(0 < n <= grant['capacity'] and all(digest(k) for k in ids)
            and n == len(set(ids)) == len(slots) == len(set(slots))
            and all(natural(i) and i < grant['capacity'] for i in slots)
            and bridge['internal_sha256'] in ids, 'TRACE_MEMBERS')
    i = ids.index(bridge['internal_sha256'])
    require(bridge['response_id'] == item['response']['id'] and natural(bridge['choice'])
            and bridge['choice'] == 0 and bridge['input_sha256'] == key[1]
            and digest(key[1]) and natural(bridge['slot_epoch'])
            and bridge['prompt_sha256'] == key[2] and natural(bridge['cached'])
            and bridge['cached'] == key[3] and natural(bridge['slot']) and bridge['slot'] == slots[i],
            'TRACE_BRIDGE')
    offsets = batch['query_start_loc']
    valid, physical = batch['num_tokens'], batch['num_tokens_after_padding']
    mask = batch['is_padding']
    require(natural(batch['local_step']) and batch['dummy'] is False and batch['profiling'] is False
            and batch['speculative'] is False and batch['batch_sharder'] is False
            and natural(valid) and natural(physical) and 0 < valid <= physical
            and len(offsets) == n + 1 and all(natural(x) for x in offsets)
            and offsets[0] == 0 and offsets[-1] == valid and all(a < b for a,b in zip(offsets, offsets[1:]))
            and len(batch['positions']) == len(batch['input_ids']) == len(mask) == physical
            and all(type(x) is bool for x in mask) and not any(mask[:valid]) and all(mask[valid:]),
            'TRACE_PHYSICAL')
    logits = batch['logits_indices']
    require(all(len(batch[k]) == n for k in ('num_sampled','num_rejected','sampled_ids','logits_indices'))
            and all(natural(j) for j in logits) and logits == [b-1 for b in offsets[1:]]
            and all(natural(x) and x <= 1 for x in batch['num_sampled'])
            and all(natural(x) and x == 0 for x in batch['num_rejected'])
            and batch['num_sampled'][i] == 1, 'TRACE_SAMPLING_MASK')
    selected = item['tokens'][step]
    start, end = offsets[i:i+2]
    prefix = item['response']['prompt_token_ids'] + item['tokens'][:step]
    first = len(prefix) - (end-start)
    require(first >= key[3] and batch['prefix_sha256'] == _sha(prefix)
            and batch['logits_row'] == i and natural(batch['logits_row'])
            and all(natural(x) for x in batch['positions'][start:end]+batch['input_ids'][start:end])
            and batch['positions'][start:end] == list(range(first, len(prefix)))
            and batch['input_ids'][start:end] == prefix[first:]
            and natural(batch['sampled_ids'][i]) and batch['sampled_ids'][i] == selected,
            'TRACE_POSITION')
    values = batch['column_logprobs']
    require(selected in columns and set(values) == {str(k) for k in columns}
            and all(type(x) in (int,float) and math.isfinite(x) and -9999 < x <= 0 for x in values.values())
            and values[str(selected)] == scores[step]['logprob'] == max(values.values())
            and digest(batch['effective_mask_sha256']), 'TRACE_SCORE_COLUMNS')
    return dict(owner=grant, step=batch['local_step'], response_id=bridge['response_id'],
                epoch=bridge['slot_epoch'], layout_sha256=_sha({k:batch[k] for k in
                ('query_start_loc','positions','input_ids','is_padding','num_sampled','num_rejected',
                 'logits_indices','idx_mapping')}),
                slot=slots[i], internal=ids[i], prefix_sha256=_sha(prefix), target_position=len(prefix),
                logits_row=i, hidden_row=logits[i], input_position=len(prefix)-1, token=selected,
                columns=values, effective_mask_sha256=batch['effective_mask_sha256'],
                num_tokens=valid, physical=physical, schedule_sha256=_sha(batch),
                same_schedule_proven=False, causation_established=False)


def paired_samples(before, restored, pre, off):
    """Compare actual score columns at first divergence, never different free prefixes.

    pre/off must each carry an independently checked grant, bridge and batch.
    The current step layout match does not assert equal earlier schedules.
    """
    delta = first_difference(before, restored)
    require(delta is not None, 'TRACE_NO_ID_CHANGE')
    columns = [delta[k]['token'] for k in ('before','restored')]
    a, b = (sample(item, delta['step'], **witness, columns=columns)
            for item, witness in ((before, pre), (restored, off)))
    require(a['response_id'] != b['response_id'] and a['internal'] != b['internal']
            and a['owner']['run'] == b['owner']['run'] and a['prefix_sha256'] == b['prefix_sha256'],
            'TRACE_REPEAT')
    same_worker = all(a['owner'][k] == b['owner'][k] for k in ('rank','tp','boot','engine'))
    if same_worker:
        require(b['step'] > a['step'] and (a['slot'] != b['slot'] or b['epoch'] > a['epoch']),
                'TRACE_STALE_STEP')
    gaps = [x['columns'][str(columns[0])] - x['columns'][str(columns[1])] for x in (a,b)]
    return dict(before=a, restored=b, before_id_minus_restored_id=gaps,
                strict_reversal=gaps[0] > 0 > gaps[1], same_worker=same_worker,
                same_effective_mask=a['effective_mask_sha256'] == b['effective_mask_sha256'],
                same_current_layout=a['layout_sha256'] == b['layout_sha256'],
                same_schedule_proven=False, causation_established=False)


def measurement_request(body):
    """Return a distinct measurement input, without changing a sealed business request."""
    require(body.get('return_token_ids') is True and body.get('logprobs') is True
            and type(body.get('temperature')) in (int, float) and body['temperature'] == 0
            and body.get('n', 1) == 1 and body.get('top_logprobs') == 5
            and not body.get('stream') and not body.get('logprob_token_ids')
            and 'return_tokens_as_token_ids' not in body, 'TRACE_MEASURE_REQUEST')
    return dict(body, return_tokens_as_token_ids=True)


def encoded_scores(before, restored, original_request):
    """Join two actual API columns. A missing runner-up is not recoverable from its rank."""
    import re
    request = measurement_request(original_request)
    require(before['input_sha256'] == _sha(request) == restored['input_sha256']
            and before['response']['id'] != restored['response']['id'], 'TRACE_MEASURE_ID')
    delta = first_difference(before, restored)
    require(delta is not None, 'TRACE_NO_ID_CHANGE')
    ids = (delta['before']['token'], delta['restored']['token'])
    rows = []
    for item, selected in zip((before, restored), ids, strict=True):
        top = _scores(item)['content'][delta['step']]
        require(top['token'] == 'token_id:' + str(selected), 'TRACE_SELECTED_ID')
        values = {}
        for entry in top['top_logprobs']:
            label = entry['token']
            require(type(label) is str and re.fullmatch(r'token_id:(0|[1-9][0-9]*)', label),
                    'TRACE_ID_FORMAT')
            token = int(label[9:])
            require(token not in values, 'TRACE_DUPLICATE_ID')
            values[token] = entry['logprob']
        require(values.get(selected) == top['logprob'], 'TRACE_SELECTED_COLUMN')
        rows.append([values.get(t) for t in ids])
    gaps = [None if None in row else row[0]-row[1] for row in rows]
    complete = None not in gaps
    return dict(request_sha256=_sha(request), original_request_sha256=_sha(original_request),
                columns=list(ids), step=delta['step'], prefix_sha256=delta['before']['prefix_sha256'],
                values=rows, before_id_minus_restored_id=gaps, columns_observed=complete,
                strict_reversal=(gaps[0] > 0 > gaps[1]) if complete else None,
                worker_schedule_proven=False, effective_mask_proven=False, causation_established=False)
