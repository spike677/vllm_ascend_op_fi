"""Isolated W13 diagnostic. Retain coordinates and counts, never tensor values."""
from collections import Counter, defaultdict

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_projection_events import require
from .service_projection_measurement import FIXED_MODES, MODES, ROUTE_FIXED, analyse, numbers, schema


def picks(batch, spans, origins):
    """First effective row and lowest local destination slot per source request."""
    best = {}
    for slot, row, expert in zip(batch.slots, batch.origins, batch.experts, strict=True):
        require(0 <= row < len(origins) and origins[row] is not None and
                0 <= slot < batch.total, 'ROUTED_SAMPLE_PADDING')
        if row not in best or slot < best[row][0]:
            best[row] = slot, expert
    groups = defaultdict(list)
    for span in spans:
        engine, offset = origins[span.start]
        require(all(origins[i] == (engine, offset+i-span.start)
                    for i in range(span.start, span.stop)), 'ROUTED_SAMPLE_SOURCE')
        groups[engine].append((span.start, span.stop))
    for engine, segments in groups.items():
        start, end = segments[0][0], segments[-1][1]
        require(origins[start][1] == 0 and all(a[1] == b[0] for a,b in zip(segments,segments[1:])),
                'ROUTED_SAMPLE_DOMAIN')
        selected = []
        for idx, (lo,hi) in enumerate(segments):
            row = next((i for i in range(lo,hi) if i in best), None)
            if row is not None:
                selected.append((idx, row, *best[row]))
        if selected:
            yield engine, start, end, segments, selected


def _take(x, ids):
    return x.index_select(0, torch.tensor(ids, dtype=torch.long, device=x.device))


def _record(mode, gain, x, original, emission, domain, link, step):
    engine, start, end, segments, selected = domain
    members, rows, slots, experts = zip(*selected)
    src = _take(x, rows)
    q, s, b, t = (_take(tensor, slots) for tensor in (*original, *emission.pair))
    indices = tuple(Span(str(k),i,i+1) for i,k in enumerate(members))
    data = numbers(src, q, s, b, t, indices, mode=mode, gain=gain)
    positions = [i-start for i in rows]
    if mode == 'shared_int8':
        require(2 <= len(segments) <= 8 and end-start <= 2048 and 0 < x.shape[1] <= 5120,
                'ROUTED_SAMPLE_SHAPE')
        peaks = torch.stack([x[a:z].abs().amax().float() for a,z in segments])
        expected = peaks.amax() / 127
        data['requests_below_peak'] = int((peaks < peaks.max()).sum().item())
        # Review the full source matrix before fanout. Compare only the actual
        # local destinations. Never derive a shared peak from the local subset.
        active = x[start:end].float()
        scale = t.view(-1)[0].expand(len(active),1).contiguous()
        value = active / scale
        rounded = torch.round(value)
        cast = rounded.clamp(-128,127).to(torch.int8)
        ref = src.float().cpu() / t.view(-1,1).cpu()
        data['rounding'] = dict(width=x.shape[1], valid_rows=len(active),
            **analyse(ref, _take(value,positions).cpu(), _take(rounded,positions).cpu(),
                      _take(cast,positions).cpu(), ref.round().clamp(-128,127).to(torch.int8), b.cpu()))
    else:
        expected = s if mode in FIXED_MODES else s * gain
    data['device_scale_equal'] = bool((t == expected).all().item())
    return dict(step=step, consumers=[link['path']], rows=[end-start], members=len(segments),
                sampled=positions, routed=dict(**link, engine=engine, members=list(members),
                                              slots=list(slots), experts=list(experts),
                                              width=x.shape[1], start=start), **data)


def compare_fixed(mode, gain, source, scale, before, used, quotient, nearest, integers, result):
    """First differing integer decision on each differing code, including the floor guard."""
    # All arguments contain only one sampled row, copied to CPU by the caller.
    ref = (source * gain if mode == 'requant' else source) / scale
    require(bool(torch.isfinite(ref).all() and torch.isfinite(quotient).all()
                 and torch.isfinite(integers).all()), 'REPLAY_FINITE')

    def decision(q):
        near = q.round().clamp(-128,127).to(torch.int8)
        if mode == 'requant':
            return near, near
        return near, torch.where(near == before, q.floor().clamp(-128,127).to(torch.int8), before)

    ref_near, expected = decision(ref)
    q_near, on_device_quotient = decision(quotient)
    int_code = integers.clamp(-128,127).to(torch.int8)
    if mode == 'floor_fixed':
        # Compare the guard and the rounded value separately at the same quotient.
        near_code = nearest.clamp(-128,127).to(torch.int8)
        guarded = torch.where(near_code == before, quotient.floor().clamp(-128,127).to(torch.int8), before)
        by_round = torch.where(near_code == before, int_code, before)
    else:
        guarded, by_round = on_device_quotient, int_code
    changed = used != expected
    reproduced = changed & (result == used)
    div = on_device_quotient != expected
    guard = guarded != on_device_quotient
    rounded = by_round != guarded
    converted = result != by_round
    mixed = ((div & (guard | rounded | converted)) | (guard & (rounded | converted)) |
             (rounded & converted))
    single = reproduced & ~mixed
    def count(mask):
        return int(mask.sum().item())
    return changed, dict(quotient_changed=count(quotient != ref),
                reference_tie=count(changed & ((ref - ref.round()).abs() == .5)),
                device_tie=count(changed & ((quotient - quotient.round()).abs() == .5)),
                guard_changed=count(changed & ((q_near == before) != (ref_near == before)))
                              if mode == 'floor_fixed' else 0,
                replay_code_delta=count(used != result),
                unresolved=count(changed & (used != result)),
                division=count(single & div), guard=count(single & guard),
                rounding=count(single & rounded), conversion=count(single & converted),
                mixed=count(reproduced & mixed))


def replay_routes(batch, mode, gain, source, original, emission, selected, data):
    """Replay the packed arithmetic only for a packet with a discrepant sampled code."""
    require(mode in FIXED_MODES and source.dtype == torch.bfloat16 and source.ndim == 2
            and 0 < source.shape[1] <= 5120, 'ROUTE_REPLAY_INPUT')
    lookup = {batch.slots[s.start]:s for s in batch.spans}
    lengths = []
    stats = Counter()
    coordinates = []
    for member, row, slot, _ in selected:
        # In the original packet each sequence starts with its first local
        # token and the lowest actual destination slot for that token.
        require(slot in lookup, 'ROUTE_REPLAY_SLOT')
        r = lookup[slot]
        ids = batch.origins[r.start:r.stop]
        slots = batch.slots[r.start:r.stop]
        require(ids[0] == row and 0 < len(slots) <= 2048, 'ROUTE_REPLAY_SPAN')
        lengths.append(len(slots))
        if not data['cpu_code_difference']:
            continue
        x = _take(source, ids).float()
        s = _take(original[1], slots).float().reshape(-1,1)
        q = _take(original[0], slots)
        first = x[:1].cpu()
        if mode == 'requant':
            product = x * gain
            require(torch.equal(product[:1].cpu(), first * gain), 'ROUTE_REPLAY_PRODUCT')
            ratio = product / torch.where(s == 0, torch.ones_like(s), s)
            near = values = ratio.round()
            result = values.clamp(-128,127).to(torch.int8)
        else:
            ratio = x / s
            near = ratio.round()
            values = ratio.floor()
            result = torch.where(near.clamp(-128,127).to(torch.int8) == q,
                                 values.clamp(-128,127).to(torch.int8), q)
        mismatch, counters = compare_fixed(mode, gain, first, s[:1].cpu(), q[:1].cpu(),
                     emission.pair[0][slot:slot+1].cpu(), ratio[:1].cpu(),
                     near[:1].cpu(), values[:1].cpu(), result[:1].cpu())
        stats.update(counters)
        # Up to eight positions only. No token IDs, logits or activation values.
        for col in mismatch[0].nonzero().view(-1)[:8-len(coordinates)].tolist():
            coordinates.append([member, col])
    return dict(packed_rows=lengths, compared=dict(stats), coordinates=coordinates)


class RoutedSamples:
    """One observation per worker, path, source engine and actual replay route."""
    def __init__(self, spec, generation, *, replay=False):
        require(type(replay) is bool and (not replay or spec.mode in FIXED_MODES), 'ROUTED_REPLAY_SCOPE')
        self.replay = replay
        require(spec.mode in MODES + FIXED_MODES and type(generation) is int and generation > 0,
                'ROUTED_SAMPLE_MODE')
        self.spec, self.generation = spec, generation
        self.pending, self.closed, self.error = {}, {}, None

    def observe(self, packet, token, raw, proof, origins, step, logical, physical, mapping, path):
        if self.error:
            return
        try:
            spans = proof['spans']
            counts = Counter(origins[s.start][0] for s in spans)
            minimum = 2 if self.spec.mode == 'shared_int8' else 1
            if not any(n >= minimum and (logical, physical, mapping, engine) not in self.closed
                       for engine, n in counts.items()):
                return
            link = dict(path=path, logical=logical, physical=physical, mapping=mapping)
            for domain in picks(packet.batch, spans, origins):
                key = logical, physical, mapping, domain[0]
                if key in self.closed or self.spec.mode == 'shared_int8' and len(domain[3]) == 1:
                    continue
                require(key not in self.pending and len(self.pending)+len(self.closed)<96
                        and packet.emission is not None and not packet.emission.consumed,
                        'ROUTED_SAMPLE_OPEN')
                source = token.hidden_states
                original = raw.hidden_states, raw.dynamic_scale
                self.pending[key] = _record(self.spec.mode, self.spec.gain, source, original,
                                            packet.emission, domain, link, step)
                if self.replay:
                    data = self.pending[key]
                    data['fixed_replay'] = replay_routes(packet.batch, self.spec.mode, self.spec.gain,
                            source, original, packet.emission, domain[4], data)
        except Exception as exc:
            self.error = type(exc).__name__ + ':' + str(exc)[:100]

    def received(self, packet, step, logical, physical, mapping, path):
        if not self.pending or self.error:
            return
        try:
            first, second = packet.events
            require(packet.emission is packet.pending is packet.packet is None and
                    first['role']=='w13' and first['fused'] and first['valid'] > 0 and
                    first['consumer_reads']==1 and first['source_intact'] and
                    second['role']=='w2' and second['reason']=='FUSED_SOURCE_UNEXPOSED'
                    and second['consumer_reads']==1 and not second['changed'],
                    'ROUTED_SAMPLE_CONSUMER')
            for key, sample in self.pending.items():
                require(key[:3] == (logical, physical, mapping)
                        and sample['step']==step and sample['consumers']==[path],
                        'ROUTED_SAMPLE_JOIN')
            self.closed.update(self.pending)
            self.pending.clear()
        except Exception as exc:
            self.error = type(exc).__name__ + ':' + str(exc)[:100]

    def report(self):
        return dict(schema=ROUTE_FIXED if self.replay else schema(self.spec.mode), mode=self.spec.mode, generation=self.generation,
                    samples=list(self.closed.values()), error=self.error, pending=len(self.pending),
                    measurement_only=True, qualification_granted=False)
