"""Installed composite exercises. One key, two distinct counters, no implicit scope filter."""
if __package__:
    from . import visual_cases as cases
else:  # Staged with dedicated_trial.py, outside the repository.
    import visual_cases as cases

require = cases.require
BRANCHES = ('qsa', 'expert')


def contracts(reviewed, order, public):
    from fault_injection.b3.service_combined_scope import temporary_contract
    require(tuple(order) in (cases.BOUND_NAMES,cases.BOUND_NAMES+cases.QUANT_NAMES,cases.EXTENDED_NAMES)
            and set(public) == set(order), 'BOUND_TARGETS')
    expected = [dict(temporary_contract(n), public=public[n]) for n in order]
    selected = [r for r in reviewed if r['name'] in order]
    reviewed_modes = ['saturation', 'previous', 'requant']
    if tuple(order)!=cases.BOUND_NAMES:
        reviewed_modes.extend(['shared_int8', 'requant_scale', 'transfer', 'floor_fixed'])
    if tuple(order)==cases.EXTENDED_NAMES:
        reviewed_modes.append('previous_scale')
    require(len(selected) == len(order) and all(r in selected for r in expected)
            and [r['mode'] for r in expected] == reviewed_modes
            and all(r['recovery']==('restore_borrowed_codes' if mode=='previous' else 'release_private')
                    and r['unit']=={'previous':'borrowed_input','transfer':'consumer_scale','previous_scale':'adjacent_scale'}.get(mode,'producer')
                    for r,mode in zip(expected,reviewed_modes,strict=True)), 'BOUND_MANIFEST')
    return expected


def check_order(results, *, text=None, delta=False, edge=False):
    """Validate each completed prefix before advancing to another activation."""
    require(type(delta) is type(edge) is bool and sum(map(bool,(delta,text,edge)))<=1,'BOUND_DELTA_GRANT')
    planned=list(cases.QUANT_NAMES if delta else cases.BOUND_NAMES)
    local_delta=text in (cases.TEXT_DELTA_NAMES,cases.CACHE_DELTA_NAMES,cases.ROUTE_DELTA_NAMES,cases.TAIL_DELTA_NAMES,cases.ROLES_DELTA_NAMES,cases.ATTENTION_DELTA_NAMES,cases.VISUAL_DELTA_NAMES)
    if edge:
        planned=[cases.PREDECESSOR_NAME]
    elif local_delta:
        planned=list(text)
    elif text:
        require(text=='b3.row18.norm_output','BOUND_TEXT')
        planned.insert(1,text)
    sequence = [(name, entry) for name in planned for entry in ('dcat', 'dcatpfi-registry')]
    require(0 < len(results) <= len(sequence), 'BOUND_COUNT')
    service = results[0]['owner']['key'][0]
    last = 0
    for row, (name, entry) in zip(results, sequence[:len(results)], strict=True):
        active = row['owner']
        key = active['key']
        require(service and active['owner'] and type(key[2]) is int and key[2] > last
                and key == [service, active['owner'], key[2], name]
                and active['name'] == row['name'] == name and row['entry'] == entry
                and row['audit'] is True and (row['continued'] is True if name==text or local_delta
                                               else row['same_instance_combined'] is True),
                'BOUND_SEQUENCE')
        last = key[2]


def selection(sites, owners, identities, name):
    from fault_injection.b3.service_combined_scope import preflight
    from dcatpfi_tools.service_dedicated_worker import COMBINED_SITE
    location = COMBINED_SITE
    if name != cases.BOUND_NAMES[0]:
        from dcatpfi_tools.service_combined import site as combined_site
        location = combined_site(name)
    require(len(owners.tp) == 2 and all(len(tp) == 1 for tp in owners.tp)
            and all(site['site'] == location and site['binding'] == site['witness']
                    and site.get('reason') == 'ValueError SERVICE_READ_ONLY' and 'permit' not in site
                    for site in sites), 'COMBINED_PREGRANT')
    proof = preflight(sites, owners, identities, name)
    if name==cases.PREDECESSOR_NAME:
        scope=proof['scope']
        require(scope['qsa'] and not scope['w13'] and not scope['opaque_w2']
                and proof['recovery']=='release_private'
                and all(r['share_eligible'] for r in scope['qsa'])
                and all(g['role']=='qsa' for g in proof['missing']), 'BOUND_SCALE_SCOPE')
        return proof
    require(proof['scope']['qsa'] and proof['scope']['w13'] and all(
        gap['role'] == 'w2' and gap['reason'] == 'FUSED_SOURCE_UNEXPOSED'
        for gap in proof['missing']), 'COMBINED_SCOPE')
    if name==cases.QUANT_NAMES[2]:
        require(not proof['missing'] and proof['recovery']=='release_private','BOUND_TRANSFER_SCOPE')
    if name == cases.BOUND_NAMES[1]:
        require(not proof['missing'] and proof['recovery'] == 'restore_borrowed_codes', 'BOUND_PREVIOUS_SCOPE')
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
    if key[3]==cases.PREDECESSOR_NAME:
        require(summary['planned_roles']==['qsa'] and all(
            set(r['value']['report']['branches'])=={'qsa'} for r in reply['ranks']), 'BOUND_QSA_ONLY')
        progress=cases.saturation_progress(qsa,expert=False)
        require(sum(s['local_valid'] for s in progress)==summary['effective_tokens']
                and all(t['qsa_changed_reads']==a['attempts']['hits'] and t['qsa_reads']==a['readers']
                        and not a['attempts']['failed'] and not a['scale_history']['pending']
                        for a,t in zip(qsa,totals,strict=True)), 'BOUND_SCALE_QUERY')
        return dict(qsa=dict(progress=progress,hits=[t['qsa_changed_reads'] for t in totals],
                             readers=[t['qsa_reads'] for t in totals]))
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


def _previous(report):
    """Cross-check the actual request axis and both restored EP read operands.

    The installed controller already replays the dispatch permutation and
    recomputes each same-expert predecessor. Keep its digests and raw frames
    in the original query, distinguishing local origins from remote consumers.
    """
    from fault_injection.b3.service_expert_layers import decode_layers
    linear, ep = (report['branches'][k] for k in BRANCHES)
    axis = linear['replica_axis']
    layers = decode_layers(ep, report['rank'], ep['paths'])
    require(not axis['omitted'] and ep['steps'] == len(layers[0]), 'BOUND_PREVIOUS_INCOMPLETE')
    frames = [r['frame'] for r in layers[0] if not r['frame']['dummy']]
    require(len(frames) == len(axis['steps']) and all(
        all(f[k] == step[k] for k in ('requests', 'counts', 'slots'))
        for f, step in zip(frames, axis['steps'], strict=True)), 'BOUND_PREVIOUS_AXIS')
    eligible = sum(n > 1 for f in frames for n in f['counts'])
    events = linear['events']
    borrowed = events.get('borrowed_rows', 0)
    require(events.get('eligible_pairs', 0) == eligible * len(linear['valid_rows'])
            and 0 < borrowed == events.get('restored_rows') == sum(linear['changed_rows'].values())
            and events['intact_pairs'] == linear['readers'], 'BOUND_QSA_RESTORE')
    changed = dict(w13=0, w2=0)
    adjacent = restored_bytes = 0
    for layer in layers:
        for visit in layer:
            adjacent += visit['adjacent']
            for role, read in zip(changed, visit['reads'], strict=True):
                require(read['role'] == role and read['consumer_reads'] == 1 and read['source_intact'] is True
                        and 0 <= read['changed'] == read['restored'] <= read['eligible'] == visit['adjacent'],
                        'BOUND_EP_RESTORE')
                changed[role] += read['changed']
                if role == 'w2' and read['changed']:
                    require(read.get('restored_packet_bytes', 0) > 0, 'BOUND_W2_RESTORE')
                    restored_bytes += read['restored_packet_bytes']
    totals = report['expert_totals']
    require(adjacent == totals['adjacent'] and changed == totals['changed'] and min(changed.values()) > 0,
            'BOUND_EP_PREVIOUS')
    return dict(rank=report['rank'], eligible_requests=eligible, borrowed_restored=borrowed,
                routed_adjacent=adjacent, changed_restored=changed, w2_restored_bytes=restored_bytes)


def _short_proof(last, name, label, observed):
    expected = cases.bound_waves(name)
    reports = branch_reports(last, label)
    require(len(observed) == len(expected) and observed[-1]['progress'] ==
            cases.saturation_progress(reports, expert=label == 'expert'), 'BOUND_INCOMPLETE')
    growth = []
    for i, wave in enumerate(observed):
        before = observed[i-1] if i else {k: [0]*len(reports) for k in ('hits', 'readers')}
        hits, reads = ([y-x for x,y in zip(before[k],wave[k],strict=True)] for k in ('hits','readers'))
        require(len(hits) == len(reads) == len(reports)
                and all(0 <= h <= r for h,r in zip(hits,reads,strict=True)) and sum(reads) > 0,
                'BOUND_READ_DELTA')
        if sum(hits):
            growth.append(i)
    require(len(growth) >= 2, 'BOUND_NO_CONTINUATION')
    proof = dict(probe=cases.QUANT_DELTA if name in cases.QUANT_NAMES else cases.BOUND_CYCLES, requested=[len(indices) for indices in expected],
                 changed_waves=growth, final=observed[-1]['progress'], qualification_granted=False)
    if label == 'qsa':
        proof['shared'] = [r['routes'].get('shared', 0) for r in reports]
        require(sum(proof['shared']) > 0, 'BOUND_SHARED')
        if name==cases.QUANT_NAMES[0]:
            pairs=[sum(a[2] for s in r['replica_axis']['steps']
                       for a in s.get('shared_fields',{}).values()) for r in reports]
            require(not any(r['replica_axis']['omitted'] for r in reports)
                    and sum(pairs)>0 and 0 not in growth,'BOUND_SHARED_PRODUCER')
            proof['shared_both']=pairs
        if name==cases.QUANT_NAMES[2]:
            require(all(r['events']['scaled_rows']==r['events']['valid_rows_read']
                        and r['events']['intact_pairs']==r['readers'] for r in reports),
                    'BOUND_TRANSFER_INPUT')
    elif name==cases.QUANT_NAMES[2]:
        changes=[r['value']['report']['expert_totals']['changed'] for r in last['ranks']]
        require(all(c['w13']>0 and c['w2']>0 for c in changes)
                and not last['combined']['missing'],'BOUND_TRANSFER_CONSUMERS')
        proof['changed']=changes
    elif name == cases.BOUND_NAMES[1]:
        proof['previous'] = [_previous(r['value']['report']) for r in last['ranks']]
    else:
        changes = [r['value']['report']['expert_totals']['changed'] for r in last['ranks']]
        require(all(c['w13'] > 0 and c['w2'] == 0 for c in changes) and last['combined']['missing'],
                'BOUND_OPAQUE_W2')
        proof['changed'] = changes
    return proof


def finish(opened, clean, last, waves, *, registry, bound=False):
    terminal = clean['evidence']['combined']
    ranks = [t['rank'] for t in terminal['members']]
    edge=bound and opened['active_key']['key'][3]==cases.PREDECESSOR_NAME
    roles=('qsa',) if edge else BRANCHES
    require(clean['recovery_proven'] is True and terminal == last['combined']
            and len(set(ranks)) == len(ranks) == 2
            and ranks == [r['rank'] for r in clean['evidence']['applied']]
            and (terminal['planned_roles']==['qsa'] if edge else
                 sum(t['remote_to_idle'] for t in terminal['members']) > 0), 'COMBINED_TERMINAL')
    for row, installed in zip(clean['evidence']['applied'], opened['evidence']['drained'], strict=True):
        require(row['rank'] == installed['rank'] and row['boot'] == installed['boot']
                and set(row['branches']) == set(roles)==set(installed['branches']), 'COMBINED_RESTORE_MEMBER')
        for label in roles:
            b = row['branches'][label]
            if edge:
                require(b['scale_history_released'] is True,'BOUND_SCALE_RELEASE')
            require(b['idle_audit'] is b['restored'] is b['bytes_verified'] is True
                    and b['operands'] == installed['branches'][label]['unmodified']
                    and all(b[k] == 0 for k in ('hooks', 'leases', 'bindings', 'owners')),
                    'COMBINED_RESTORE')
    proof = {}
    deltas = {}
    if bound:
        name = opened['active_key']['key'][3]
        require(terminal['key'] == opened['active_key']['key']
                and terminal['operation'] == opened['evidence']['operation']
                and (all(g['role']=='qsa' for g in terminal['missing']) if edge else
                     (not terminal['missing']) == (name in (cases.BOUND_NAMES[1],cases.QUANT_NAMES[2]))), 'BOUND_TERMINAL')
    for label in roles:
        observed = [w[label] for w in waves]
        if edge:
            reports=branch_reports(last,label)
            parts=[r['scale_history']['producers'] for r in reports]
            require(len(observed)==len(cases.bound_waves(name)) and all(group and all(
                p.get('cross_changed',0)>0 and p['target_rows']>0 for p in group.values())
                for group in parts),'BOUND_SCALE_CONTINUITY')
            proof[label]=dict(producers=parts,history_released=True)
        elif bound:
            proof[label] = _short_proof(last, name, label, observed)
        else:
            proof[label] = cases.saturation_proof(branch_reports(last, label), observed,
                                                 expert=label == 'expert', registry=registry)
        # Require the same multi-wave, two-member evidence as each original trial.
        counts = [[0, 0]] + [w['hits'] for w in observed]
        deltas[label] = [[y-x for x, y in zip(a, b, strict=True)] for a, b in zip(counts, counts[1:])]
        require(all(n > 0 for n in observed[-1]['hits'] + observed[-1]['readers'])
                and (bound or sum(min(w) > 0 for w in deltas[label]) >= 2),
                'COMBINED_CONTINUITY')
    return dict(waves=waves, owner=opened['active_key'], same_instance_combined=True,
                both=True, continued=True, audit=True, selection={}, changed_read_deltas=deltas,
                missing=terminal['missing'],
                partial_scope=bool(terminal['missing']), qualification_granted=False), proof
