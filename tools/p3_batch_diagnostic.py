"""Host-only first-failure investigation; never relax recovery or reset a Worker."""
from pathlib import Path


def snapshot(w, rpc, label):
    results = {}
    for action in ('audit', 'status', 'evidence'):
        try:
            value = rpc(action, {})
            w.save(label + '-' + action + '.json', value)
            results[action] = dict(saved=True)
        except Exception as error:
            value = dict(error=type(error).__name__ + ':' + str(error))
            w.save(label + '-' + action + '-error.json', value)
            results[action] = dict(saved=False, **value)
    w.save(label + '-snapshot.json', results)
    return results


def run(w, m, q, records, save, root, *, warmup=False, baseline_only=False, text_between=None):
    from contract_foundation_window import zero
    body = dict(records['quant.batch_scale_crowding']['requests'][0])
    if baseline_only:body.pop('return_token_ids',None)
    assert isinstance(body['prompt'], list) and len(body['prompt']) == 8
    folder = Path(root) / 'batch-diagnostic'
    folder.mkdir(exist_ok=False)
    zero(m.rpc('audit'))
    w.save('batch-diagnostic/plan.json', dict(warmup_runs=int(warmup), baseline_runs=3,
        adaptive_retries=False, baseline_only=baseline_only, interleaved_text=text_between is not None,
        recovery_check='bitwise', qualification_granted=False))
    if warmup:
        save('BATCH_DIAGNOSTIC', phase='fixed_warmup')
        q.generate(folder, 'cold-warmup', body)
        snapshot(w, m.rpc, 'batch-diagnostic/cold-warmup')
        zero(m.rpc('audit'))
    if text_between is not None:
        q.generate(folder, 'interleaved-text', text_between)
        snapshot(w, m.rpc, 'batch-diagnostic/interleaved-text')
        zero(m.rpc('audit'))
    rounds = []
    for index in range(3):
        save('BATCH_DIAGNOSTIC', phase='no_injection_baseline', case=index)
        rounds.append(q.generate(folder, 'baseline-%d' % index, body))
        snapshot(w, m.rpc, 'batch-diagnostic/baseline-%d' % index)
        zero(m.rpc('audit'))
    equal = rounds[0] == rounds[1] == rounds[2]
    w.save('batch-diagnostic/no-injection-review.json', dict(
        rounds=3, all_equal=equal, comparisons=[rounds[0] == value for value in rounds],
        warmup_runs=int(warmup), adaptive_retries=False,
        same_request_choice_index_order=True, injection_attempted=False,
        qualification_granted=False))
    if baseline_only:
        result=dict(status='NO_INJECTION_STABLE' if equal else 'NO_INJECTION_DRIFT',
            injection_attempted=False, previous_failure_overridden=False, qualification_granted=False)
        w.save('batch-diagnostic/conclusion.json', result)
        return result
    if not equal:
        raise AssertionError('BATCH_NO_INJECTION_OUTPUT_VARIES')
    save('BATCH_DIAGNOSTIC', phase='standard_role_trial', injection_attempted=True)
    try:
        reply = w.request('/b3/control', dict(action='trial_role', payload=dict(
            name='b3.row10.batch_scale_crowding', role='decoder.dynamic_quant_projection',
            owner='p3-batch-diagnostic')), timeout=300)
        w.save('batch-diagnostic/trial-role.json', reply)
    finally:
        snapshot(w, m.rpc, 'batch-diagnostic/after-trial')
    # Never send another inference request through a quarantined deployment.
    if reply.get('recovery_required'):
        raise AssertionError('BATCH_DIAGNOSTIC_RECOVERY_UNPROVEN')
    zero(m.rpc('audit'))
    assert reply.get('exit_code') == 0, 'BATCH_DIAGNOSTIC_ROLE_REFUSED'
    w.save('batch-diagnostic/conclusion.json', dict(
        status='DIAGNOSTIC_TRIAL_RECOVERED', previous_failure_overridden=False,
        qualification_granted=False))
