"""Bounded, isolated numeric observations of real dynamic quantization packets.

No tensor data, model values, paths supplied by the caller, or request IDs are
exported. An observation becomes visible only after the packet has been consumed
by every declared reader in the step.
"""
import json
import os
from pathlib import Path

import torch

from fault_injection.b3.quant_squeeze_evidence import _metrics
from fault_injection.b3.service_projection_events import Edge, require


PROFILE = 'projection-numeric-v1'
ROUNDING = 'projection-shared-rounding-v1'
MODES = ('saturation', 'shared_int8', 'requant_scale')
FIXED = 'projection-fixed-scale-v1'
ROUTE_FIXED = 'projection-w13-fixed-check-v1'
GATE_GAIN = 'projection-gate-gain-v1'
FIXED_MODES = ('requant', 'floor_fixed')


def schema(mode):
    return FIXED if mode in FIXED_MODES else PROFILE


def select(profile, task, contracts):
    model = {'q4-dp-queries':'q4', 'q4-ep-stack':'q4', 'v41-batched-routed':'v41',
             'v41-batched-queries':'v41', 'v41-batched-shared':'v41'}.get(task)
    detail = profile.get('measurement') == ROUNDING
    require(not detail or task == 'v41-batched-queries', 'MEASURE_PROTOCOL')
    routed_fixed = profile.get('measurement') == ROUTE_FIXED
    require(not routed_fixed or task == 'q4-ep-stack', 'MEASURE_PROTOCOL')
    fixed = routed_fixed or profile.get('measurement') == FIXED
    gain_replay = profile.get('measurement') == GATE_GAIN
    require(not gain_replay or task == 'v41-batched-shared', 'MEASURE_PROTOCOL')
    modes = ('requant',) if gain_replay else FIXED_MODES if fixed else MODES
    wanted = dict(model=model, protocol=task, operation='dedicated-visual',
                  measurement=ROUTE_FIXED if routed_fixed else GATE_GAIN if gain_replay else
                  ROUNDING if detail else FIXED if fixed else PROFILE)
    if model == 'q4':
        wanted['api_count'] = 1
    require(model and profile == wanted, 'MEASURE_PROTOCOL')
    names = [k for mode in modes for k, c in contracts.items() if c.mode == mode]
    require(len(names) == len(modes) and {contracts[n].mode for n in names} == set(modes),
            'MEASURE_NAMES')
    return [k for k in names if contracts[k].mode == 'shared_int8'] if detail else names


def install_session(session, generation):
    from .service_dedicated_worker import replay
    task = replay(label=True)
    if task not in ('q4-ep-stack','v41-batched-routed'):
        return install(session.dispatch, generation)
    from fault_injection.b3.service_catalogue import CONTRACTS
    from .service_routed_measurement import RoutedSamples
    from .service_ep_inputs import Session
    from .service_ep_temporary import LayerSession
    profile = json.loads(Path('/trial/profile.json').read_bytes())
    names = select(profile, task, CONTRACTS)
    q4 = task == 'q4-ep-stack'
    require(os.environ.get('DCAT_QUANT_SAMPLE') == 'isolated' and
            type(session) is (LayerSession if q4 else Session) and
            session.route_observer is None and session.module.scope.name in names and
            session.spec.mode == CONTRACTS[session.module.scope.name].mode and
            not session.inv.identity['plugin'] and not session.inv.identity['measure'] and
            (not session.steps and not session.active if q4 else
             not session.proofs and session.batch_axis is not None and not session.dispatch.events),
            'MEASURE_ROUTED_ISOLATION')
    session.route_observer = RoutedSamples(session.spec, generation, replay=profile['measurement'] == ROUTE_FIXED)


def install(dispatch, generation):
    from fault_injection.b3.service_catalogue import CONTRACTS
    from .service_dedicated_worker import replay
    task = replay(label=True)
    profile = json.loads(Path('/trial/profile.json').read_bytes())
    require(task not in ('q4-ep-stack','v41-batched-routed'), 'MEASURE_DISPATCH_ONLY')
    allowed = select(profile, task, CONTRACTS)
    require(os.environ.get('DCAT_QUANT_SAMPLE') == 'isolated' and
            dispatch.scope.name in allowed and dispatch.spec.mode == CONTRACTS[dispatch.scope.name].mode
            and not dispatch.identity['plugin'] and not dispatch.identity['measure']
            and dispatch.step is None and not dispatch.events and not dispatch.measure
            and dispatch.observer is None and type(generation) is int and generation > 0,
            'MEASURE_ISOLATION')
    # Also enables the existing byte comparisons immediately before each QMM.
    if task == 'v41-batched-shared':
        require({role for _, group in dispatch.scope.physical for role, _, _ in group}
                == {'shared_gate_up', 'shared_down'}, 'MEASURE_SHARED_BINDING')
        observer = GateSamples(dispatch.spec, generation, gain_replay=profile['measurement'] == GATE_GAIN)
    else:
        observer = ProducerSamples(dispatch.spec, generation, detail=profile['measurement'] == ROUNDING)
    dispatch.measure = True
    dispatch.observer = observer


def fixed_reference(x, original, scale, codes, used, mode, gain):
    """CPU counterfactuals on sampled positions only. Never export model values."""
    require(mode in FIXED_MODES and scale.dtype == used.dtype and scale.shape == used.shape
            and x.ndim == 2 and len(x) == scale.numel() and torch.equal(scale, used) and x.shape == original.shape == codes.shape
            and original.dtype == codes.dtype == torch.int8
            and bool(torch.isfinite(x).all()) and bool(torch.isfinite(scale).all())
            and bool((scale > 0).all()), 'MEASURE_FIXED_INPUT')
    s = scale.float().reshape(-1, 1)
    raw = x / s
    require(bool(torch.isfinite(raw).all()), 'MEASURE_FIXED_NONFINITE')
    nearest = raw.round().clamp(-128, 127)
    matched = original == nearest
    changed = original != codes
    def count(mask):
        return int(mask.sum().item())
    proof = dict(gain=gain, nearest_matches=count(matched),
                 changed_outside_nearest=count(changed & ~matched))
    if mode == 'requant':
        before_clip = (x * gain / s).round()
        require(bool(torch.isfinite(before_clip).all()), 'MEASURE_FIXED_GAIN')
        expected = before_clip.clamp(-128, 127)
        gain_only = matched & changed & (expected == codes)
        strict = (before_clip > -128) & (before_clip < 127)
        proof.update(gain_changes=count(gain_only), gain_interior=count(gain_only & strict))
    else:
        before_clip = raw.floor()
        expected = torch.where(matched, before_clip.clamp(-128, 127), original.float())
        # Both codes must be strictly internal. Retain CPU/device divergence
        # separately. A clipped result is never evidence for a rounding rule.
        interior = matched & (nearest > -128) & (nearest < 127) & (before_clip > -128) & (before_clip < 127)
        down = interior & changed & (codes == before_clip) & (codes.float() == nearest - 1)
        negative = down & (raw < 0) & (codes != raw.trunc())
        proof.update(interior=count(interior), down_one=count(down),
                     negative_floor_not_trunc=count(negative),
                     toward_positive=count(interior & (codes > original)),
                     held_outside_nearest=count(~matched & ~changed))
    return expected.to(torch.int8), before_clip, proof


def numbers(source, q, scale, codes, used, spans, *, mode=None, gain=None):
    """First valid row per request. Pair counts stay inside that row."""
    def sample(tensor):
        return torch.cat([tensor[r.start:r.start+1] for r in spans]).detach().cpu()
    x, a, s, b, t = map(sample, (source, q, scale, codes, used))
    x = x.float()
    metrics = _metrics(x, a, s, b, t, 'observed')
    before_end = (a == -128) | (a == 127)
    after_end = (b == -128) | (b == 127)
    require(bool((torch.isfinite(t) & (t > 0)).all()), 'MEASURE_SCALE')
    extra = {}
    if mode in FIXED_MODES:
        expected, rounded, proof = fixed_reference(x, a, s, b, t, mode, gain)
        extra['fixed'] = proof
    else:
        rounded = (x / t.view(-1,1)).round()
        expected = rounded.clamp(-128,127).to(torch.int8)
    clipped = (rounded < -128) | (rounded > 127)
    return dict(elements=a.numel(), code_changes=metrics['code_changes'],
                scale_changes=metrics['scale_changes'], merged_pairs=metrics['merged_normal_pairs'],
                new_zero=int(((a != 0) & (b == 0)).sum()),
                new_endpoint=int((~before_end & after_end).sum()),
                new_clipped=int((~before_end & after_end & clipped & (b == expected)).sum()),
                cpu_code_difference=int((b != expected).sum()),
                mae_before=metrics['mae_before'], mae_used=metrics['mae_used'], **extra)


def analyse(reference, device, rounded, used, expected, codes):
    """Compare scalar arithmetic stages in memory. Publish counts, never input values."""
    cpu = reference.round()
    div = device.round()
    from_div = div.clamp(-128, 127).to(torch.int8)
    from_round = rounded.clamp(-128, 127).to(torch.int8)
    check = (codes != expected)
    # Distinguish the first diverging *integer decision*. An FP32 quotient
    # delta below the rounding boundary need not change a single code.
    from_div_diff = (from_div != expected)
    rounding_diff = (from_round != from_div)
    cast_diff = (used != from_round)
    replay_diff = (used != codes)
    require(torch.isfinite(reference).all().item() and torch.isfinite(device).all().item()
            and torch.isfinite(rounded).all().item(),
            'ROUNDING_REPLAY_INVALID')
    def n(mask):
        return int(mask.sum().item())
    # Codes not reproduced by the replay remain unresolved even if a previous
    # arithmetic stage would also have differed from the CPU reference.
    matched = check & ~replay_diff
    division = matched & from_div_diff & ~rounding_diff & ~cast_diff
    rounding = matched & ~from_div_diff & rounding_diff & ~cast_diff
    conversion = matched & ~from_div_diff & ~rounding_diff & cast_diff
    mixed = matched & ~(division | rounding | conversion)
    tied = (device - div).abs() == .5
    near = (reference - cpu).abs()
    return dict(
        quotient_fp32_delta=n(device != reference),
        quotient_code_delta=n(from_div_diff),
        device_round_code_delta=n(rounding_diff), cast_code_delta=n(cast_diff),
        reproduced_cast=n(conversion), mixed_stage=n(mixed),
        device_ties=n(tied),
        device_round_delta_at_tie=n(tied & rounding_diff),
        reproduced_division=n(division), reproduced_round=n(rounding),
        unresolved=n(check & replay_diff), replay_code_delta=n(replay_diff),
        reference_ties=n(near == .5), differing_at_reference_tie=n(check & (near == .5)),
        differing_at_device_tie=n(check & tied),
        max_abs_quotient_delta=float((device-reference).abs().max().item()),
        max_half_distance=float((.5-near[check]).max().item()) if check.any().item() else None)


def replay_division(source, codes, used, spans, *, width=1280):
    """Replay the shared_codes arithmetic once. Do not repeat a model call."""
    size = sum(r.stop-r.start for r in spans)
    require(len(spans) >= 2 and 0 < size <= 2048 and source.ndim == 2
            and source.shape[1] == width and 0 < width <= 5120, 'ROUNDING_DOMAIN')
    # Repeat the original valid-row packing before division to retain the
    # production vector shape. Use the received scale, not a re-derived peak.
    def packed(t):
        if size == len(source):
            return t
        return torch.cat([t[r.start:r.stop] for r in spans], dim=0)
    active = packed(source).float()
    scale = packed(used).reshape(-1, 1)
    require(scale.dtype == torch.float32 and scale.is_contiguous()
            and bool((scale == scale[0]).all().item()), 'ROUNDING_NOT_SHARED')
    quotient = active / scale
    rounded = torch.round(quotient)
    replay = rounded.clamp(-128,127).to(torch.int8)
    offsets = []
    start = 0
    for r in spans:
        offsets.append(start)
        start += r.stop-r.start
    def subset(t):
        return torch.cat([t[i:i+1] for i in offsets]).detach().cpu()
    ref = subset(active) / subset(scale)
    expected = ref.round().clamp(-128,127).to(torch.int8)
    return dict(valid_rows=size, width=active.shape[1],
                **analyse(ref, subset(quotient), subset(rounded), subset(replay),
                          expected, subset(packed(codes))))


def replay_gate_gain(source, codes, received_scale, spans, gain):
    """Repeat only the elementwise arithmetic on each original valid slice.

    This observation must not invoke the model or replace its output again.
    Match the multiply on the sampled rows before attributing a discrepancy
    to division. Never retain values or padded lanes.
    """
    require(0 < len(spans) <= 8 and source.ndim == 2 and 0 < source.shape[1] <= 5120
            and source.shape == codes.shape and codes.dtype == torch.int8
            and received_scale.numel() == len(source)
            and received_scale.dtype == torch.float32
            and all(0 <= r.start < r.stop <= len(source) for r in spans)
            and all(a.stop <= b.start for a,b in zip(spans,spans[1:]))
            and sum(r.stop-r.start for r in spans) <= 2048, 'GAIN_DOMAIN')
    reference, divisions, rounded, converted, actual = [], [], [], [], []
    for r in spans:
        x = source[r.start:r.stop].float()
        s = received_scale[r.start:r.stop].reshape(-1, 1)
        product = x * gain
        ratio = product / torch.where(s == 0, torch.ones_like(s), s)
        integers = ratio.round()
        replayed = integers.clamp(-128,127).to(torch.int8)
        expected_product = x[:1].cpu() * gain
        require(torch.equal(expected_product, product[:1].cpu()), 'GAIN_PRODUCT')
        reference.append(expected_product / s[:1].cpu())
        divisions.append(ratio[:1].cpu())
        rounded.append(integers[:1].cpu())
        converted.append(replayed[:1].cpu())
        actual.append(codes[r.start:r.start+1].cpu())
    ref = torch.cat(reference)
    expected = ref.round().clamp(-128,127).to(torch.int8)
    return dict(width=source.shape[1], valid_rows=sum(r.stop-r.start for r in spans),
                **analyse(ref, torch.cat(divisions), torch.cat(rounded), torch.cat(converted),
                          expected, torch.cat(actual)))


class ProducerSamples:
    """Sample one complete packet per producer path and actual route, not every decode."""
    def __init__(self, spec, generation, *, detail=False, gain_replay=False):
        require(not detail or spec.mode == 'shared_int8', 'ROUNDING_MODE')
        require(type(gain_replay) is bool and (not gain_replay or
                type(self) is GateSamples and spec.mode == 'requant' and not detail), 'GAIN_MODE')
        self.gain_replay = gain_replay
        self.detail = detail
        self.spec = spec
        self.generation = generation
        self.pending = {}
        self.closed = {}
        self.error = None

    def observe(self, source, pair, spans, edges, result, step, *, gate=None):
        if self.error or self.spec.mode == 'shared_int8' and len(spans) < 2:
            return
        paths = tuple(r.path for r in edges)
        key = paths if gate is None else (gate['logical'], gate['physical'], gate['mapping'])
        if key in self.closed or key in self.pending:
            return
        try:
            require(1 <= len(spans) <= 8 and len(self.closed)+len(self.pending) < 64,
                    'MEASURE_LIMIT')
            # Count only positions visible even to the shortest prefix reader.
            count = min(r.rows for r in edges)
            visible = tuple(r for r in spans if r.start < count)
            if not visible:
                return
            q, s = pair
            b, t = result
            sample = numbers(source, q, s, b, t, visible, mode=self.spec.mode, gain=self.spec.gain)
            if self.spec.mode == 'shared_int8':
                # Keep the whole valid source domain in the scale check even
                # when one physical consumer sees only a prefix.
                peaks = torch.stack([source[r.start:r.stop].abs().amax().float() for r in spans])
                expected = peaks.amax() / 127
                tied = int((peaks == peaks.amax()).sum().item())
                sample['requests_below_peak'] = len(spans) - tied
                if self.detail or gate is not None:
                    require(len(visible) == len(spans) and len(paths) == 1, 'ROUNDING_PREFIX')
                    width = 1280 if gate is None else gate['width']
                    sample['rounding'] = replay_division(source, b, t, spans, width=width)
            else:
                expected = s if self.spec.mode in FIXED_MODES else s * self.spec.gain
            if self.gain_replay:
                require(gate is not None and len(visible) == len(spans) and len(paths) == 1
                        and gate['width'] == source.shape[1], 'GAIN_READER')
                sample['rounding'] = replay_gate_gain(source, b, t, spans, self.spec.gain)
            same = [(t[r.start:r.stop] == (expected if expected.ndim == 0 else
                                         expected[r.start:r.stop])).all() for r in spans]
            sample['device_scale_equal'] = bool(torch.stack(same).all().item())
            if gate is not None:
                sample['shared_gate'] = gate
            self.pending[key] = dict(step=step, consumers=list(paths), rows=[r.rows for r in edges],
                                       members=len(spans), sampled=[r.start for r in visible], **sample)
        except Exception as exc:
            # Do not turn a diagnostic failure into a failed forward on one
            # rank. The offline reviewer rejects this entire measurement.
            self.error = type(exc).__name__ + ':' + str(exc)[:100]

    def close(self, readbacks):
        for paths, record in self.pending.items():
            require(all(p in readbacks and readbacks[p]['physical'] == n
                        for p,n in zip(paths,record['rows'],strict=True)), 'MEASURE_CLOSURE')
        self.closed.update(self.pending)
        self.pending.clear()

    def report(self):
        variant = GATE_GAIN if self.gain_replay else ROUNDING if self.detail else schema(self.spec.mode)
        return dict(schema=variant, mode=self.spec.mode, generation=self.generation,
                    samples=list(self.closed.values()), error=self.error, pending=len(self.pending),
                    measurement_only=True, qualification_granted=False)

class GateSamples(ProducerSamples):
    """A gate reads codes. Its activation reads scales. Down has no float input here."""

    def observe_gate(self, source, original, chain, mapping, dispatch):
        if self.error:
            return
        try:
            physical = chain.physical
            edge = Edge(dispatch.paths[id(physical.gate)], physical.gate, chain.rows)
            gate = dict(logical=chain.role, physical=physical.layer, mapping=mapping,
                        width=chain.hidden, down=dispatch.paths[id(physical.down)])
            self.observe(source, original, chain.spans, (edge,), (chain.q, chain.s),
                         dispatch.events['steps']+1, gate=gate)
        except Exception as exc:
            self.error = type(exc).__name__ + ':' + str(exc)[:100]

    def close_gates(self, records, step):
        if not self.pending or self.error:
            return
        try:
            received = {(r['logical'], r['physical'], r['mapping']): r for r in records}
            require(len(received) == len(records), 'GATE_DUPLICATE')
            for key, sample in self.pending.items():
                r = received[key]
                require(sample['step'] == step and r['consumed'] and
                        r['valid'] == r['executed'] == r['rows'] == sample['rows'][0] and
                        r['dequant_scale'] == 'fp32_swiglu' and r['join'] == 'torch._foreach_add[0][0]',
                        'GATE_READER_CHAIN')
            self.closed.update(self.pending)
            self.pending.clear()
        except Exception as exc:
            self.error = type(exc).__name__ + ':' + str(exc)[:100]
