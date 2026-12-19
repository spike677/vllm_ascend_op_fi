"""Isolated W13 diagnostic. Retain coordinates and counts, never tensor values."""
from collections import Counter, defaultdict

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_projection_events import require
from .service_projection_measurement import FIXED_MODES, MODES, analyse, numbers, schema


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


class RoutedSamples:
    """One observation per worker, path, source engine and actual replay route."""
    def __init__(self, spec, generation):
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
        return dict(schema=schema(self.spec.mode), mode=self.spec.mode, generation=self.generation,
                    samples=list(self.closed.values()), error=self.error, pending=len(self.pending),
                    measurement_only=True, qualification_granted=False)
