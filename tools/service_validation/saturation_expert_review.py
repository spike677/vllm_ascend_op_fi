"""Row 9, Qwen4 DP2/TP1 AllGather. Replay the common sample and audit the full stream."""
from fault_injection.b3.service_expert_layers import check_prefix, decode_layers, encode_layers, layer_packets

from .dedicated_review import require
from .ep_packet_review import canonical, routes
from .ep_scale_review import count_routes


def _replay(reports, owners, layout, epoch, paths, k, *, mode='saturation'):
    group = owners.members
    require(len(reports) == len(group) == 2 and owners.tp == tuple((r,) for r in group)
            and layout.members == owners.ep and all(r.get('stream') and r['ticket'] and r['pins'] > 0
            and r['placement'] == layout.identity and r['pending_join'] is False
            and r['rejected'] == 0 for r in reports), 'SATURATION_EP_SCOPE')
    tracks = [decode_layers(r, rank, paths) for rank, r in zip(group, reports, strict=True)]
    if k is None:
        # Offline replay of a self-describing retained pair. A stream without
        # examples always needs the width from the caller's bound dispatch.
        require(all(rows[0] for rows in tracks), 'SATURATION_EP_FANOUT')
        k = len(tracks[0][0][0]['ids'][0])
    checked = layer_packets([dict(r, pending_join=True) for r in reports], layout, group,
                            k=k, epoch=epoch, mode=mode, paths=paths)
    require(canonical(checked) == canonical(reports), 'SATURATION_EP_JOIN')
    return tracks, k


def _increment(now, old):
    keys = ('completed', 'tokens', 'local_tokens', 'physical_rows', 'excluded', 'dispatch_steps',
            'active_pairs', 'from_peer', 'remote_to_idle', 'hits', 'retained')
    d = {key: now[key] - (old[key] if old else 0) for key in keys}
    for key in ('slots', 'per_engine'):
        if old:
            require(all(a >= b for a, b in zip(now[key], old[key], strict=True)), 'SATURATION_EP_TRAFFIC')
    changed = now['changed']
    require(set(changed) == {'w13', 'w2'} and all(type(n) is int and n >= 0 for n in changed.values())
            and changed['w2'] == 0, 'SATURATION_EP_OPAQUE')
    d['changed'] = changed['w13'] - (old['changed']['w13'] if old else 0)
    require(min(d.values()) >= 0 and d['retained'] <= d['completed']
            and d['hits'] <= d['dispatch_steps'] <= min(d['active_pairs'], d['completed'])
            and d['hits'] <= d['changed'] <= d['active_pairs']
            and bool(d['hits']) == bool(d['changed'])
            and d['remote_to_idle'] <= d['from_peer'] <= d['active_pairs']
            and d['local_tokens'] <= d['tokens'] <= d['physical_rows'], 'SATURATION_EP_DELTA')
    if old:
        require(now['max_batched_tokens'] == old['max_batched_tokens']
                and (d['completed'] or old == now)
                and (not d['completed'] or all(old[key] != now[key] for key in
                     ('schedule', 'selection', 'transfer', 'orders_sha256')))
                and (old['last_business'] == now['last_business'] if not d['local_tokens']
                     else now['last_business'] > old['completed']), 'SATURATION_EP_PROGRESS')
    return d


def analyze(reports, *, owners, layout, epoch, paths, previous=None, k=None):
    """Counts are cumulative. delta is per wave and owner, including remote-only work."""
    group = owners.members
    tracks, k = _replay(reports, owners, layout, epoch, paths, k)
    if previous is not None:
        _replay(previous, owners, layout, epoch, paths, k)
    return stream_evidence(reports, tracks, group, layout, epoch, paths, previous, k)


def stream_evidence(reports, tracks, group, layout, epoch, paths, previous, k):
    """Use only after _replay verified the mode, placement and every stream."""
    common = reports[0]['replayed_steps']
    distribution, delta = [], []
    for j, (rank, r) in enumerate(zip(group, reports, strict=True)):
        old = previous[j] if previous is not None else None
        if old:
            require(r['ticket'] == old['ticket'] and r['pins'] == old['pins']
                    and old['records'] == r['records'][:len(old['records'])], 'SATURATION_EP_PREFIX')
        states = r['stream']
        axis = ('physical_rows', 'tokens', 'local_tokens', 'last_business', 'max_batched_tokens',
                'peak_local_rows', 'peak_valid', 'peak_gathered')
        require(all(all(s[key] == states[0][key] for key in axis) for s in states),
                'SATURATION_EP_AXIS')
        rows = [_increment(s, old['stream'][i] if old else None) for i, s in enumerate(states)]
        inc = {key: sum(d[key] for d in rows) for key in
               ('hits', 'changed', 'active_pairs', 'dispatch_steps', 'remote_to_idle', 'from_peer')}
        inc.update(rank=rank, steps=rows[0]['completed'], source_tokens=rows[0]['local_tokens'],
                   readers=2 * inc['dispatch_steps'], retained=rows[0]['retained'])
        delta.append(inc)
        distribution.append(dict(rank=rank, steps=r['steps'], retained=r['retained_steps'],
            dispatch_steps=r['dispatch_steps'], active_pairs=r['active_pairs'], changed=r['changed'],
            remote_to_idle=r['remote_to_idle'], missing_changes=[], by_path={},
            peak_valid=states[0]['peak_valid'], peak_gathered=states[0]['peak_gathered'],
            peak_local_rows=states[0]['peak_local_rows'], max_batched_tokens=states[0]['max_batched_tokens'],
            nonbusiness_exceptions=r['nonbusiness_exceptions']))

    # This suffix is backed by the runtime stream only. No per-request
    # attribution, slot order or joint code/scale claim past the paired prefix.
    suffix = dict(steps=reports[0]['steps'] - common, hits=0, readers=0, changed=0, remote_to_idle=0)
    for layer, path in enumerate(paths):
        pair = [t[layer][:common] for t in tracks]
        for step in zip(*pair, strict=True):
            routes(step, group, layout, k)
            require(all(r['calls'] == ['w13', 'w2', 'combine', 'reduce_scatter']
                        and r['returned'] == r['frame']['total'] for r in step), 'SATURATION_EP_RETURN')
        tokens, traffic, idle, seen = count_routes([dict(records=v) for v in pair], group, layout, k)
        for j, (rank, r) in enumerate(zip(group, reports, strict=True)):
            s = r['stream'][layer]
            owned = set(layout.slots[layout.members.index(rank)])
            observed = set(r['by_path'][path]['experts_seen'])
            reads = [row['reads'][0] for row in pair[j]]
            changed = sum(x['changed'] for x in reads)
            samples = sum(x['changed'] > 0 for x in reads)
            dispatch = sum(x['valid'] > 0 for x in reads)
            live_hits, live_reads = s['hits'] - samples, s['dispatch_steps'] - dispatch
            live_changes = s['changed']['w13'] - changed
            require(0 <= live_hits <= live_reads <= suffix['steps'] and
                    live_hits <= live_changes <= s['active_pairs'] - sum(x['valid'] for x in reads)
                    and bool(live_hits) == bool(live_changes), 'SATURATION_EP_SUFFIX')
            suffix['hits'] += live_hits
            suffix['readers'] += 2 * live_reads
            suffix['changed'] += live_changes
            suffix['remote_to_idle'] += s['remote_to_idle'] - idle[rank]
            sample = [tokens[j], idle[rank], *(traffic[i, rank] for i in range(len(group)))]
            total = [s['local_tokens'], s['remote_to_idle'], *s['per_engine']]
            require(seen[rank] <= observed <= owned and all(a <= b for a, b in zip(sample, total, strict=True))
                    and (not r['sample_complete'] or (sample == total and seen[rank] == observed)),
                    'SATURATION_EP_SAMPLE')
            if not s['changed']['w13']:
                distribution[j]['missing_changes'].append(path + '.w13')
            distribution[j]['by_path'][path] = dict(incoming=s['per_engine'], changed=s['changed'],
                sampled_changed=changed, remote_to_idle=s['remote_to_idle'], unseen=sorted(owned - observed),
                orders_sha256=s['orders_sha256'], dispatch_steps=s['dispatch_steps'], hits=s['hits'])
    return dict(epoch=epoch, placement=layout.identity, branch='AllGather', paths=list(paths), k=k,
                admitted_roles=['w13'], w2='FUSED_SOURCE_UNEXPOSED', distribution=distribution,
                steps=reports[0]['steps'], replayed_steps=common, sample_complete=reports[0]['sample_complete'],
                source_tokens=[r['stream'][0]['local_tokens'] for r in reports],
                stack_cross_engine=sum(r['from_peer'] for r in reports),
                remote_to_idle=sum(r['remote_to_idle'] for r in reports),
                change_on_all_paths=all(not d['missing_changes'] for d in distribution),
                all_experts_observed=all(not v['unseen'] for d in distribution for v in d['by_path'].values()),
                hits=sum(r['attempts']['hits'] for r in reports), readers=sum(r['readers'] for r in reports),
                after_prefix=suffix, delta=delta)


def last_read(previous, prepared, final, *, owners, layout, epoch, paths, k=None, mode='saturation'):
    """Only empty DP steps are permitted after the query and before detach."""
    tracks, k = _replay(final, owners, layout, epoch, paths, k, mode=mode)
    _replay(previous, owners, layout, epoch, paths, k, mode=mode)
    ready = []
    for rank, entry in zip(owners.members, prepared, strict=True):
        if 'report' in entry:
            require(entry['rank'] == rank and entry['ok'] is True, 'SATURATION_EP_PREPARE')
            entry = entry['report']
        ready.append(entry)
    refs = ['frame_source' in r for r in ready]
    require(all(refs) == any(refs) and len({r['steps'] for r in ready}) == 1, 'SATURATION_EP_REF')
    complete = []
    for rank, start, middle, end, layers in zip(owners.members, previous, ready, final, tracks, strict=True):
        require(start['steps'] <= middle['steps'] <= end['steps'] and not middle['open_step']
                and not middle['recovery_required'] and middle['rejected'] == 0, 'SATURATION_EP_CLEAN')
        for before, referenced in ((start, False), (middle, all(refs))):
            check_prefix(before, end, rank, referenced=referenced)
            more = (end['steps'] - before['steps']) * len(paths)
            a = before['attempts']
            require(end['attempts'] == dict(a, attempts=a['attempts'] + more, skips=a['skips'] + more),
                    'SATURATION_EP_ATTEMPTS')
        # Recover compressed frames only after the original digest references
        # have been verified against the same rank's applied.final prefix.
        if all(refs):
            n = len(middle['records'])
            restored = encode_layers(epoch, rank, paths, [v[:n] for v in layers])
            middle = dict(middle, frames=restored['frames'])
            del middle['frame_source']
        complete.append(middle)
    _replay(complete, owners, layout, epoch, paths, k, mode=mode)
    return final[0]['steps'] - previous[0]['steps']
