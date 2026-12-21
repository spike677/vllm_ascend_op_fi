"""Replay the two consumers of one installed Q4 DP2/TP1 saturation session."""
from dcatpfi_tools.records import section
from dcatpfi_tools.service_combined import joined_status, verify_prepared
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_layers import check_prefix, decode_layers, encode_layers
from fault_injection.b3.service_expert_replica import verify_inputs

from . import combined_trial as trial, saturation_review as linear, saturation_expert_review as routed
from .dedicated_review import check_members, require, switch
from .ep_packet_review import canonical
from .replica_projection_review import check_routing, engine_rows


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


def cycle(doc, apis, permit, contract, cfe, owners, sites, proof, plan):
    name, public = contract['name'], contract['public']
    program = 'dcatpfi-registry' if cfe else 'dcat'
    label = ('cfe-' if cfe else 'dcat-') + public.split('.')[-1]
    ids = apis[0]['identity']
    members, boots = owners.members, owners.boots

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
    verify_prepared(ev['drained'], ev['discovery'], owners)
    for site in sites:
        current = ev['discovery'][str(site['rank'])]
        require(current['permit'] == permit['sha256'] and all(current[k] == site[k] for k in
                ('binding', 'rank', 'boot', 'witness', 'site', 'name', 'qsa', 'expert')),
                'COMBINED_PINNED')
    layout = verify_inputs([s['expert'] for s in sites], owners, name, layered=True)
    options = dict(owners=owners, layout=layout, epoch=fingerprint([key, op, layout.identity]),
                   paths=proof['scope']['w13'], k=sites[0]['expert']['dispatch']['k'])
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
        distribution = routed.analyze(expert, previous=old_ep, **options)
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
    result, proofs = trial.finish(opened, clean, query, waves, registry=cfe)
    expected = dict(result, name=name, public=public, entry=program, baseline=[r['tokens'] for r in base],
                    restored=[r['tokens'] for r in recovered])
    require(doc(label+'-continuity') == proofs and doc(label+'-result') == expected, 'COMBINED_RESULT')
    return dict(result, program=program, variant=name, public=public, generation=key[2],
                operation=[op, stop['operation']], persistent=result['continued'], states_restored=True,
                changed=[a['tokens'] != b['tokens'] for a, b in zip(base, injected, strict=True)],
                restored_equal=[a['tokens'] == b['tokens'] for a, b in zip(base, recovered, strict=True)],
                effective_rows=effective, requested=requests, continuity=proofs, observed=observed,
                tail_dummy_steps=tail, visible_paths_changed=covered,
                change_on_all_paths=covered and not proof['missing'])
