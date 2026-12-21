"""Replay same-service Q4 temporary sessions on the blue DP2/TP1 topology."""
from dcatpfi_tools.records import section
from dcatpfi_tools.service_combined import joined_status, verify_prepared
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_layers import check_prefix, decode_layers, encode_layers
from fault_injection.b3.service_expert_replica import verify_inputs

from . import combined_trial as trial, saturation_review as linear, saturation_expert_review as routed
from .dedicated_review import check_members, require, switch
from .ep_packet_review import canonical
from .replica_projection_review import check_routing, engine_rows


def bound_plans(profile, images, record):
    cases = trial.cases
    require(profile['protocol'] == 'q4-combined' and profile['api_count'] == 1
            and profile['model'] == 'q4' and profile['exercise'] == cases.BOUND_CYCLES
            and set(record) == set(cases.BOUND_NAMES), 'BOUND_PLAN')
    plans = {}
    for name in cases.BOUND_NAMES:
        waves, hashes = cases.bound_waves(name), cases.bound_hashes(images, name)
        require(record[name] == dict(indices=waves, hashes=hashes), 'BOUND_INPUTS')
        # bound_hashes regenerates unparsed CLI payloads; indices can recur across waves.
        wire = {}
        for indices, digests in zip(waves, hashes, strict=True):
            for i, digest in zip(indices, digests, strict=True):
                require(wire.setdefault(i, digest) == digest, 'BOUND_REQUEST_CHANGED')
        plans[name] = dict(bound=True, dcat=waves, registry=waves, hashes=wire)
    return plans


def bound_reads(reports, qsa, previous, *, owners, layout, epoch, paths, k, mode):
    """Replay every source and physical return in the short multi-activation exercise."""
    from .qsa_producer_review import validate_operand
    tracks, k = routed._replay(reports, owners, layout, epoch, paths, k, mode=mode)
    roles = ('w13', 'w2') if mode == 'previous' else ('w13',)
    missing = []
    for i, (r, linear_report) in enumerate(zip(reports, qsa, strict=True)):
        axis = linear_report['replica_axis']
        require(not axis['omitted'] and r['sample_complete'] and r['steps'] == r['replayed_steps'],
                'BOUND_PREFIX')
        if previous:
            old = previous[i]
            require(old['ticket'] == r['ticket'] and old['pins'] == r['pins']
                    and old['records'] == r['records'][:len(old['records'])], 'BOUND_HISTORY')
        if mode == 'previous' and linear_report['steps']:
            validate_operand(linear_report, mode)
        for path, visits in zip(paths, tracks[i], strict=True):
            frames = [x['frame'] for x in visits if not x['frame']['dummy']]
            require(len(visits) == r['steps'] and len(frames) == len(axis['steps']) and all(
                not f['profile'] and all(f[key] == s[key] for key in ('counts', 'requests', 'slots'))
                for f, s in zip(frames, axis['steps'], strict=True)), 'BOUND_LOCAL_SOURCES')
            changed = r['by_path'][path]['changed']
            for role in roles:
                if not changed[role]:
                    missing.append([owners.members[i], path, role])
            if 'w2' not in roles:
                require(changed['w2'] == 0, 'BOUND_FUSED_W2')
    for layer in zip(*tracks, strict=True):
        for step in zip(*layer, strict=True):
            routed.routes(step, owners.members, layout, k)
            require(all(v['calls'] == ['w13', 'w2', 'combine', 'reduce_scatter']
                        and v['returned'] == v['frame']['total'] for v in step), 'BOUND_RETURN')
    return dict(epoch=epoch, placement=layout.identity, branch='AllGather', admitted_roles=list(roles),
                mode=mode, steps=reports[0]['steps'], missing_changes=missing,
                reads=[r['readers'] for r in reports], changed=[r['changed'] for r in reports],
                remote_to_idle=[r['remote_to_idle'] for r in reports], change_on_all_paths=not missing)


def restore_prefix(prepared, final):
    """A compacted receipt references its own applied.final, never another query."""
    restored = []
    flags = ['frame_source' in r['branches']['expert'] for r in prepared]
    require(all(flags) == any(flags), 'COMBINED_PARTIAL_REFERENCE')
    for before, end in zip(prepared, final, strict=True):
        rank = before['rank']
        require(end['rank'] == rank and end['boot'] == before['boot'], 'COMBINED_TAIL_OWNER')
        r = before['branches']['expert']
        last = end['branches']['expert']
        check_prefix(dict(r, **before['expert_totals']), dict(last, **end['expert_totals']),
                     rank, referenced=all(flags))
        if all(flags):
            tracks = decode_layers(last, rank, last['paths'])
            frames = encode_layers(last['epoch'], rank, last['paths'],
                                   [seq[:len(r['records'])] for seq in tracks])
            r = dict(r, frames=frames['frames'])
            del r['frame_source']
        restored.append(dict(before, branches=dict(before['branches'], expert=r)))
    return restored


def clean_bindings(discovery, applied, members):
    """Tie each detached branch to its own startup ticket and last live report."""
    require([r['rank'] for r in applied] == list(members) and
            set(discovery) == set(map(str, members)), 'COMBINED_CLEAN_MEMBERS')
    for row in applied:
        site, final = discovery[str(row['rank'])], row['final']
        require(row['rank'] == site['rank'] == final['rank']
                and row['boot'] == site['boot'] == final['boot']
                and set(row['branches']) == set(final['branches']) == set(trial.BRANCHES),
                'COMBINED_CLEAN_MEMBER')
        for label in trial.BRANCHES:
            ticket = site[label]['ticket']
            require(ticket and row['branches'][label].get('scope') == ticket ==
                    final['branches'][label].get('ticket'), 'COMBINED_CLEAN_TICKET')


def previous_usage(rows):
    """The short blue fixture's full/truncated lengths are checked against
    previous-render.json by qsa_producer_review. Cache hits are per response.
    """
    lengths = (101, 93, 101, 93, 101, 93, 101)
    observed = []
    for row in rows:
        index = row['index']
        usage = row['response'].get('usage') or {}
        prompt = usage.get('prompt_tokens')
        decoded = usage.get('completion_tokens')
        cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        require(type(index) is int and 0 <= index < len(lengths)
                and type(prompt) is int and prompt == lengths[index]
                and type(decoded) is int and decoded == len(row['tokens']) == 4
                and type(cached) is int and 0 <= cached < prompt, 'BOUND_PREVIOUS_USAGE')
        observed.append(dict(index=index, prompt_tokens=prompt, completion_tokens=decoded,
                             cached_tokens=cached))
    return observed


def cycle(doc, apis, permit, contract, cfe, owners, sites, proof, plan):
    name, public = contract['name'], contract['public']
    program = 'dcatpfi-registry' if cfe else 'dcat'
    label = ('cfe-' if cfe else 'dcat-') + public.split('.')[-1]
    ids = apis[0]['identity']
    members, boots = owners.members, owners.boots
    usage_by_phase = {}

    def action(phase, verb):
        argv = [program, verb, section(public) if cfe else public]
        require(doc(label+'-'+phase+'-command') == dict(argv=argv, exit=0), 'COMBINED_ARGV')
        receipt = doc(label+'-'+phase)
        require(receipt['exit_code'] == 0, 'COMBINED_EXIT')
        return receipt

    def response(phase, indices):
        rows = doc(label+'-'+phase)
        require([r['index'] for r in rows] == indices, 'COMBINED_INPUTS')
        for row in rows:
            i = row['index']
            choice, = row['response']['choices']
            require(row['input_sha256'] == plan['hashes'][i] and choice['index'] == 0
                    and choice['token_ids'] == row['tokens'] and len(row['tokens']) == (66 if i > 8 else 4),
                    'COMBINED_RESPONSE')
        if bound and contract['mode'] == 'previous':
            usage_by_phase[phase] = previous_usage(rows)
        return rows

    shown = action('show', 'show')
    check_members(shown['ranks'], members, boots)
    require(shown['service'] == owners.service and shown['identity'] == ids
            and all(r['value']['supported'] for r in shown['ranks']), 'COMBINED_DISCOVERY')
    opened = action('open', 'enable' if cfe else 'inject')
    active, ev = opened['active_key'], opened['evidence']
    key, op = active['key'], ev['operation']
    require(key[0] == owners.service and key[1] == active['owner'] and key[3] == active['name'] == name,
            'COMBINED_ACTIVATION')
    before = switch(opened, key, apis, 'enable', permit)
    start = ev['combined']
    require(start['key'] == key and start['operation'] == op and start['binding'] == proof['binding']
            and start['missing'] == proof['missing'] and start['effective_tokens'] == 0
            and [x['rank'] for x in start['members']] == list(members)
            and all(not any(x[k] for k in ('qsa_reads', 'qsa_changed_reads', 'expert_reads',
                                            'expert_changed_calls', 'expert_pairs')) for x in start['members']),
            'COMBINED_INITIAL')
    bound = plan.get('bound', False)
    from inspect import signature
    options={'name':name} if bound else {}
    if 'profile' in signature(verify_prepared).parameters:
        options['profile']=ids[0]['profile']
    verify_prepared(ev['drained'], ev['discovery'], owners, **options)
    for site in sites:
        current = ev['discovery'][str(site['rank'])]
        require(current['permit'] == permit['sha256'] and all(current[k] == site[k] for k in
                ('binding', 'rank', 'boot', 'witness', 'site', 'name', 'qsa', 'expert')),
                'COMBINED_PINNED')
    layout = verify_inputs([s['expert'] for s in sites], owners, name, layered=True)
    options = dict(owners=owners, layout=layout, epoch=fingerprint([key, op, layout.identity]),
                   paths=proof['scope']['w13'], k=sites[0]['expert']['dispatch']['k'])
    if bound:
        options['mode'] = contract['mode']
    paths = {pair[k] for pair in proof['scope']['qsa'] for k in ('qkv', 'index')}

    def replay(rows, summary):
        joined = []
        actual = joined_status(rows, sites, owners, ids, key=key, operation=op, details=joined)
        require(actual == summary and actual['effective_tokens'] == effective, 'COMBINED_JOIN')
        for row, full in zip(rows, joined, strict=True):
            totals = row['expert_totals']
            require(totals and canonical({k: full[k] for k in totals}) == totals, 'COMBINED_TOTALS')
        return [r['branches']['qsa'] for r in rows], joined

    schedule = plan['registry' if cfe else 'dcat']
    base = response('base', schedule[0])
    requests = effective = 0
    old_qsa = old_ep = None
    observed, waves = [], []
    for i, indices in enumerate(schedule):
        responses = response('wave-'+str(i), indices)
        requests += len(responses)
        effective += linear.work(responses)
        query = action('query-'+str(i), 'status' if cfe else 'query')
        check_members(query['ranks'], members, boots)
        require(query['active_key'] == active and query['identity'] == ids
                and query['service'] == owners.service and all(
                    v['owner'] == key[1] and v['request_count_source'] == 'api_completed_since_enable'
                    and v['request_count'] == requests for v in (r['value'] for r in query['ranks'])),
                'COMBINED_TRAFFIC')
        rows = [r['value']['report'] for r in query['ranks']]
        qsa, expert = replay(rows, query['combined'])
        seen = [linear.qsa_reads(r, old_qsa[j] if old_qsa else None, ids[j], paths)
                for j, r in enumerate(qsa)]
        axes = [r['replica_axis'] for r in qsa]
        domains = engine_rows(owners, [s[0] for s in seen], axes)
        if any(axis['omitted'] for axis in axes):
            require(sum(map(len, domains)) <= requests, 'COMBINED_REQUEST_SAMPLE')
        else:
            check_routing(domains, requests)
        distribution = (bound_reads(expert, qsa, old_ep, **options) if bound else
                        routed.analyze(expert, previous=old_ep, **options))
        covered = all(s[1] == paths for s in seen) and distribution['change_on_all_paths']
        observed.append(dict(effective_rows=effective, requested=len(indices),
                             qsa=[s[2] for s in seen], expert=distribution))
        waves.append(trial.wave(query, opened))
        old_qsa, old_ep = qsa, expert

    clean = action('clean', 'disable' if cfe else 'clean')
    after = switch(clean, key, apis, 'disable', permit)
    require(sum(after)-sum(before) == requests and all(b >= a for a, b in zip(before, after, strict=True)),
            'COMBINED_TRAFFIC_TOTAL')
    stop = clean['evidence']
    clean_bindings(ev['discovery'], stop['applied'], members)
    final = [r['final'] for r in stop['applied']]
    middle = restore_prefix([r['report'] for r in stop['prepared_workers']], final)
    ready_qsa, ready_ep = replay(middle, stop['combined'])
    last_qsa, last_ep = replay(final, stop['combined'])
    tail = dict(qsa=linear.qsa_tail(qsa, ready_qsa, last_qsa, [x['replica']['engine'] for x in ids]),
                expert=routed.last_read(expert, ready_ep, last_ep, **options))
    for phase in ('idle', 'final'):
        idle = doc(label+'-'+phase)
        check_members(idle['ranks'], members, boots)
        require(idle['exit_code'] == 0 and idle['active_key'] is None and idle['inflight'] == 0
                and idle['service'] == owners.service and idle['identity'] == ids and all(
                    r['value']['owner'] is None and r['value']['report'] == dict(idle=True, pins=0)
                    for r in idle['ranks']), 'COMBINED_IDLE')
    recovered, injected = response('restored', schedule[0]), response('wave-0', schedule[0])
    result, proofs = trial.finish(opened, clean, query, waves, registry=cfe, **({'bound': True} if bound else {}))
    expected = dict(result, name=name, public=public, entry=program, baseline=[r['tokens'] for r in base],
                    restored=[r['tokens'] for r in recovered])
    require(doc(label+'-continuity') == proofs and doc(label+'-result') == expected, 'COMBINED_RESULT')
    return dict(result, program=program, variant=name, public=public, generation=key[2],
                operation=[op, stop['operation']], persistent=result['continued'], states_restored=True,
                changed=[a['tokens'] != b['tokens'] for a, b in zip(base, injected, strict=True)],
                restored_equal=[a['tokens'] == b['tokens'] for a, b in zip(base, recovered, strict=True)],
                effective_rows=effective, requested=requests, continuity=proofs, observed=observed,
                **({'usage_by_phase': usage_by_phase} if usage_by_phase else {}),
                tail_dummy_steps=tail, visible_paths_changed=covered,
                change_on_all_paths=covered and not proof['missing'])
