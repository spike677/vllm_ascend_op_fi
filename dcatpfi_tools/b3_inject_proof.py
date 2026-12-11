"""Pure review of one inject's bounded, exclusive validation requests."""
import hashlib
import json
import re


class ProofRejected(ValueError):
    pass


def require(ok, code):
    if not ok:
        raise ProofRejected(code)


def by_rank(rows, members):
    require(isinstance(rows, list) and len(rows) == len(members)
        and all(isinstance(row, dict) and type(row.get('rank')) is int for row in rows)
        and sorted(row['rank'] for row in rows) == sorted(members), 'M2_RANK_SET_UNPROVEN')
    require(all(row.get('ok') is True for row in rows), 'M2_RANK_REJECTED')
    return {row['rank']: row['value'] for row in rows}


def proof(*, statuses, frames, members, owner, generation, recipe, digest, request_ids, initial, allow_unproven=False):
    """All frames must belong to this attempt, with complete target coverage.

    Persistent writes occur during enable, so their initial write count is
    bound to this owner/contract and consumption must increase during the
    validation frames. A legal non-owner vocabulary rank has zero writes but
    must still execute its real LM-head reader. No numerical-effect threshold
    is used as a substitute for hit/consumer proof.
    """
    require(bool(request_ids) and len(set(request_ids)) == len(request_ids), 'M2_REQUEST_IDENTITIES_REQUIRED')
    status_map = by_rank(statuses, members)
    frame_map = by_rank(frames, members)
    initial_map = by_rank(initial, members)
    result = []
    warnings = []
    schedules = []
    for rank in members:
        status, page, before = status_map[rank], frame_map[rank], initial_map[rank]
        for row in (status, before):
            require(row.get('owner') == owner and row.get('generation') == generation
                and row.get('recipe_sha256') == digest, 'M2_STALE_OWNER_OR_GENERATION')
        require(not status.get('failure') and not status.get('audit', {}).get('recovery_required'), 'M2_RUNTIME_FAILURE')
        targets, original = status.get('targets', []), before.get('targets', [])
        names = [t['name'] for t in targets]
        require(names and len(set(names)) == len(names) and names == [t['name'] for t in original], 'M2_TARGET_IDENTITY_CHANGED')
        require(page.get('complete') is True and page.get('dropped') == 0
            and page.get('count_columns') == ['applied', 'consumed', 'failed'], 'M2_FRAME_LOG_INCOMPLETE')
        rows = page.get('frames', [])
        require(bool(rows), 'M2_ZERO_HIT')
        summed = [[0, 0, 0] for _ in targets]
        observed = set()
        sequence = -1
        batch_seen = False
        schedule = []
        for frame in rows:
            require(frame.get('rank') == rank and frame.get('owner') == owner
                and frame.get('generation') == generation and frame.get('recipe_sha256') == digest,
                'M2_FRAME_IDENTITY_MISMATCH')
            require(type(frame.get('sequence')) is int and frame['sequence'] > sequence, 'M2_FRAME_ORDER_UNPROVEN')
            sequence = frame['sequence']
            scheduled = frame.get('scheduled', {})
            require(scheduled and all(type(v) is int and v > 0 for v in scheduled.values()), 'M2_SCHEDULE_UNPROVEN')
            require(set(scheduled) <= set(request_ids), 'M2_FOREIGN_REQUEST_IN_VALIDATION')
            observed.update(scheduled)
            schedule.append((sequence, sorted(scheduled.items())))
            batch_seen |= len(scheduled) >= 2
            require(not frame.get('failure'), 'M2_FRAME_FAILED')
            delta = frame.get('target_count_delta', [])
            require(len(delta) == len(targets) and all(len(row) == 3 and
                all(type(v) is int and v >= 0 for v in row) for row in delta), 'M2_COUNT_SHAPE_INVALID')
            for total, values in zip(summed, delta):
                for column in range(3):
                    total[column] += values[column]
        require(observed == set(request_ids) == set(status.get('requests', [])), 'M2_REQUEST_COVERAGE_INCOMPLETE')
        if recipe.get('handler') == 'batch':
            require(batch_seen, 'M2_BATCH_COHORT_NOT_OBSERVED')
        guards = status.get('vocabulary_guards', {})
        allowed_zero = set()
        if recipe.get('handler') == 'vocabulary_zero':
            allowed_zero = {n for n, why in guards.items() if why == 'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'}
            require(set(guards) == allowed_zero and allowed_zero <= set(names), 'M2_VOCABULARY_OWNERSHIP_UNPROVEN')
        else:
            require(not guards, 'M2_UNEXPECTED_ZERO_WRITE_EXCEPTION')
        for now, old, delta in zip(targets, original, summed):
            require(all(type(now.get(k)) is int and type(old.get(k)) is int
                and now[k] >= 0 and old[k] >= 0 for k in ('applied', 'consumed', 'failed')), 'M2_COUNTS_INVALID')
            require([now[k] - old[k] for k in ('applied', 'consumed', 'failed')] == delta, 'M2_COUNT_FRAME_JOIN_UNPROVEN')
            require(old['consumed'] == 0, 'M2_FAILED_OR_STALE_COUNTS')
            if allow_unproven:
                if now['failed'] or delta[1] == 0:
                    warnings.append(dict(rank=rank,target=now['name'],code='CONSUMPTION_UNPROVEN',failed=now['failed']))
            else:
                require(now['failed'] == 0, 'M2_FAILED_OR_STALE_COUNTS')
                require(delta[1] > 0, 'M2_CONSUMER_NOT_OBSERVED:' + now['name'])
            if now['name'] in allowed_zero:
                require(now['applied'] == 0, 'M2_VOCABULARY_ZERO_GUARD_CONTRADICTION')
            else:
                require(now['applied'] > 0, 'M2_ZERO_HIT:' + now['name'])
                if recipe.get('kind') != 'weight':
                    require(old['applied'] == 0 and delta[0] > 0, 'M2_STALE_WRITE_COUNT')
        schedules.append(schedule)
        result.append(dict(rank=rank, targets=targets, guarded_zero_write_targets=sorted(allowed_zero),
                           frames=len(rows), requests=sorted(observed),
                           frame_records=[dict(sequence=f['sequence'],scheduled=dict(f['scheduled']),
                               target_count_delta=[list(d) for d in f['target_count_delta']]) for f in rows]))
    require(all(s == schedules[0] for s in schedules), 'M2_RANK_SCHEDULE_MISMATCH')
    require(any(t['applied'] > 0 for r in result for t in r['targets']), 'M2_GROUP_ZERO_HIT')
    return dict(status='HIT_OBSERVED_CONSUMPTION_PARTIAL' if warnings else 'HIT_AND_CONSUMER_PROVEN', warnings=warnings, owner=owner, generation=generation,
                recipe_sha256=digest, ranks=result, qualification_granted=False)


def clean_audit(rows, members):
    values = by_rank(rows, members)
    zeros = ('active_hooks', 'kv_leases', 'method_pins', 'snapshots', 'native_regions',
             'hccl_state', 'hccl_buffer_bytes', 'pending')
    for value in values.values():
        require(value.get('owner') is None and value.get('recovery_required') is False
            and all(type(value.get(k)) is int and value[k] == 0 for k in zeros), 'M2_CLEAN_AUDIT_NOT_ZERO')
    return dict(status='ALL_RANKS_CLEAN', ranks=rows)


def output_fingerprint(body, evidence, members, *, request_id, expected_choices=None):
    """Normalize transport request IDs only; preserve choice order and logits."""
    values = by_rank(evidence, members)
    choices = [dict(index=c['index'], text=c.get('text'), message=c.get('message'),
                    finish_reason=c.get('finish_reason')) for c in body.get('choices', [])]
    if expected_choices is None:expected_choices=len(choices)
    require(type(expected_choices) is int and 1<=expected_choices<=8, 'M2_EXPECTED_CHOICES_REQUIRED')
    expected_indices=set(range(expected_choices))
    if body.get('status')!='NONFINITE_RESULT':
        require(len(choices)==expected_choices and all(type(c['index']) is int for c in choices)
            and {c['index'] for c in choices}==expected_indices, 'M2_OUTPUT_CHOICE_COVERAGE_UNPROVEN')
    request_sets=[set(v.get('requests',{})) for v in values.values()]
    require(all(s==request_sets[0] for s in request_sets), 'M2_OUTPUT_RANK_REQUEST_JOIN_UNPROVEN')
    require(request_id.startswith(('cmpl-','chatcmpl-')), 'M2_OUTPUT_REQUEST_PREFIX_UNPROVEN')
    normalized = []
    for rank in members:
        requests = values[rank].get('requests', {})
        require(bool(requests), 'M2_OUTPUT_EVIDENCE_MISSING')
        # Caller's evidence is restricted to this request. Batch choice suffixes
        # preserve index order independently of the random request-id prefix.
        indexed = []
        for rid, items in requests.items():
            require(rid == request_id or rid.startswith(request_id + '-'), 'M2_OUTPUT_REQUEST_JOIN_UNPROVEN')
            suffix = rid[len(request_id):]
            # vLLM InputProcessor.assign_request_id appends exactly eight hex
            # characters to external_req_id. Completion adds the prompt index
            # before that nonce; chat has one input and no prompt-index suffix.
            if request_id.startswith('chatcmpl-'):
                require(expected_choices==1 and re.fullmatch(r'(?:-[0-9a-f]{8})?',suffix) is not None,
                        'M2_OUTPUT_CHOICE_INDEX_UNPROVEN')
                index=0
            else:
                match=re.fullmatch(r'-(0|[1-9][0-9]*)(?:-[0-9a-f]{8})?',suffix)
                require(match is not None, 'M2_OUTPUT_CHOICE_INDEX_UNPROVEN')
                index=int(match.group(1))
            indexed.append(((index,), items))
        require(len(indexed)==expected_choices and {i[0] for i,_ in indexed}==expected_indices,
                'M2_OUTPUT_CHOICE_COVERAGE_UNPROVEN')
        steps = [items for _, items in sorted(indexed)]
        require(all(items and all(item.get('request_row_join') is True
            and isinstance(item.get('logits_sha256'), str) and len(item['logits_sha256']) == 64
            for item in items) for items in steps), 'M2_FULL_LOGITS_EVIDENCE_MISSING')
        normalized.append(dict(rank=rank, requests=[dict(index=list(index), steps=items)
                                                    for index, items in sorted(indexed)]))
    payload = dict(choices=sorted(choices, key=lambda c: c['index']), logits=normalized,
                   nonfinite=body.get('status') == 'NONFINITE_RESULT')
    return dict(sha256=hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                result=payload)
