"""Installed row-9 exercise. One key, two distinct counters, no implicit scope filter."""
if __package__:
    from . import visual_cases as cases
else:  # Staged with dedicated_trial.py, outside the repository.
    import visual_cases as cases

require = cases.require
BRANCHES = ('qsa', 'expert')


def selection(sites, owners, identities, name):
    from fault_injection.b3.service_combined_scope import preflight
    from dcatpfi_tools.service_dedicated_worker import COMBINED_SITE
    require(len(owners.tp) == 2 and all(len(tp) == 1 for tp in owners.tp)
            and all(site['site'] == COMBINED_SITE and site['binding'] == site['witness']
                    and site.get('reason') == 'ValueError SERVICE_READ_ONLY' and 'permit' not in site
                    for site in sites), 'COMBINED_PREGRANT')
    proof = preflight(sites, owners, identities, name)
    require(proof['scope']['qsa'] and proof['scope']['w13'] and all(
        gap['role'] == 'w2' and gap['reason'] == 'FUSED_SOURCE_UNEXPOSED'
        for gap in proof['missing']), 'COMBINED_SCOPE')
    return proof


def branch_reports(reply, label):
    return [r['value']['report']['branches'][label] for r in reply['ranks']]


def wave(reply, opened):
    """Use the controller's actual cross-rank join, never unjoined EP hit counts."""
    summary = reply['combined']
    totals = summary['members']
    key = opened['active_key']['key']
    require(summary['key'] == key and summary['operation'] == opened['evidence']['operation']
            and summary['qualification_granted'] is False and len(totals) == 2
            and [t['rank'] for t in totals] == [r['rank'] for r in reply['ranks']], 'COMBINED_KEY')
    qsa = branch_reports(reply, 'qsa')
    experts = branch_reports(reply, 'expert')
    for a, e, t in zip(qsa, experts, totals, strict=True):
        require(all(not r['first_failure'] and not r['attempts']['failed'] and not r['rejected']
                    and not r['open_step'] and not r['recovery_required'] for r in (a, e))
                and t['qsa_changed_reads'] == a['attempts']['hits']
                and t['qsa_reads'] == a['readers']
                and t['expert_changed_calls'] == sum(s['hits'] for s in e['stream'])
                and t['expert_reads'] == 2 * sum(s['dispatch_steps'] for s in e['stream']),
                'COMBINED_READER_COUNTS')
    result = {}
    for label, rows, hits, readers in (('qsa', qsa, 'qsa_changed_reads', 'qsa_reads'),
                                        ('expert', experts, 'expert_changed_calls', 'expert_reads')):
        progress = cases.saturation_progress(rows, expert=label == 'expert')
        require(sum(s['local_valid'] for s in progress) == summary['effective_tokens'],
                'COMBINED_TOKENS')
        result[label] = dict(progress=progress, hits=[t[hits] for t in totals],
                             readers=[t[readers] for t in totals])
    return result


def finish(opened, clean, last, waves, *, registry):
    terminal = clean['evidence']['combined']
    ranks = [t['rank'] for t in terminal['members']]
    require(clean['recovery_proven'] is True and terminal == last['combined']
            and len(set(ranks)) == len(ranks) == 2
            and ranks == [r['rank'] for r in clean['evidence']['applied']]
            and sum(t['remote_to_idle'] for t in terminal['members']) > 0, 'COMBINED_TERMINAL')
    for row, installed in zip(clean['evidence']['applied'], opened['evidence']['drained'], strict=True):
        require(row['rank'] == installed['rank'] and row['boot'] == installed['boot']
                and set(row['branches']) == set(BRANCHES), 'COMBINED_RESTORE_MEMBER')
        for label in BRANCHES:
            b = row['branches'][label]
            require(b['idle_audit'] is b['restored'] is b['bytes_verified'] is True
                    and b['operands'] == installed['branches'][label]['unmodified']
                    and all(b[k] == 0 for k in ('hooks', 'leases', 'bindings', 'owners')),
                    'COMBINED_RESTORE')
    proof = {}
    deltas = {}
    for label in BRANCHES:
        observed = [w[label] for w in waves]
        proof[label] = cases.saturation_proof(branch_reports(last, label), observed,
                                             expert=label == 'expert', registry=registry)
        # Require the same multi-wave, two-member evidence as each original trial.
        counts = [[0, 0]] + [w['hits'] for w in observed]
        deltas[label] = [[y-x for x, y in zip(a, b, strict=True)] for a, b in zip(counts, counts[1:])]
        require(all(n > 0 for n in observed[-1]['hits'] + observed[-1]['readers'])
                and sum(min(w) > 0 for w in deltas[label]) >= 2,
                'COMBINED_CONTINUITY')
    return dict(waves=waves, owner=opened['active_key'], same_instance_combined=True,
                both=True, continued=True, audit=True, selection={}, changed_read_deltas=deltas,
                missing=terminal['missing'],
                partial_scope=bool(terminal['missing']), qualification_granted=False), proof
