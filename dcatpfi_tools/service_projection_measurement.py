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
from fault_injection.b3.service_projection_events import require


PROFILE = 'projection-numeric-v1'
MODES = ('saturation', 'shared_int8', 'requant_scale')


def select(profile, task, contracts):
    model = {'q4-dp-queries':'q4', 'v41-batched-queries':'v41'}.get(task)
    wanted = dict(model=model, protocol=task, operation='dedicated-visual', measurement=PROFILE)
    if model == 'q4':
        wanted['api_count'] = 1
    require(model and profile == wanted, 'MEASURE_PROTOCOL')
    names = [k for mode in MODES for k, c in contracts.items() if c.mode == mode]
    require(len(names) == len(MODES) and {contracts[n].mode for n in names} == set(MODES),
            'MEASURE_NAMES')
    return names


def install(dispatch, generation):
    from fault_injection.b3.service_catalogue import CONTRACTS
    task = os.environ.get('DCAT_DEDICATED_TASK')
    profile = json.loads(Path('/trial/profile.json').read_bytes())
    allowed = select(profile, task, CONTRACTS)
    require(os.environ.get('DCAT_QUANT_SAMPLE') == 'isolated' and
            dispatch.scope.name in allowed and dispatch.spec.mode in MODES
            and not dispatch.identity['plugin'] and not dispatch.identity['measure']
            and dispatch.step is None and not dispatch.events and not dispatch.measure
            and dispatch.observer is None and type(generation) is int and generation > 0,
            'MEASURE_ISOLATION')
    # Also enables the existing byte comparisons immediately before each QMM.
    dispatch.measure = True
    dispatch.observer = ProducerSamples(dispatch.spec, generation)


def numbers(source, q, scale, codes, used, spans):
    """First valid row per request. Pair counts stay inside that row."""
    def sample(tensor):
        return torch.cat([tensor[r.start:r.start+1] for r in spans]).detach().cpu()
    x, a, s, b, t = map(sample, (source, q, scale, codes, used))
    x = x.float()
    metrics = _metrics(x, a, s, b, t, 'observed')
    before_end = (a == -128) | (a == 127)
    after_end = (b == -128) | (b == 127)
    require(bool((torch.isfinite(t) & (t > 0)).all()), 'MEASURE_SCALE')
    rounded = (x / t.view(-1,1)).round()
    clipped = (rounded < -128) | (rounded > 127)
    expected = rounded.clamp(-128,127).to(torch.int8)
    return dict(elements=a.numel(), code_changes=metrics['code_changes'],
                scale_changes=metrics['scale_changes'], merged_pairs=metrics['merged_normal_pairs'],
                new_zero=int(((a != 0) & (b == 0)).sum()),
                new_endpoint=int((~before_end & after_end).sum()),
                new_clipped=int((~before_end & clipped & (b == expected)).sum()),
                cpu_code_difference=int((b != expected).sum()),
                mae_before=metrics['mae_before'], mae_used=metrics['mae_used'])


class ProducerSamples:
    """Sample one complete packet per producer path and actual route, not every decode."""
    def __init__(self, spec, generation):
        self.spec = spec
        self.generation = generation
        self.pending = {}
        self.closed = {}
        self.error = None

    def observe(self, source, pair, spans, edges, result, step):
        if self.error or self.spec.mode == 'shared_int8' and len(spans) < 2:
            return
        paths = tuple(r.path for r in edges)
        if paths in self.closed or paths in self.pending:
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
            sample = numbers(source, q, s, b, t, visible)
            if self.spec.mode == 'shared_int8':
                # Keep the whole valid source domain in the scale check even
                # when one physical consumer sees only a prefix.
                peaks = torch.stack([source[r.start:r.stop].abs().amax().float() for r in spans])
                expected = peaks.amax() / 127
                tied = int((peaks == peaks.amax()).sum().item())
                sample['requests_below_peak'] = len(spans) - tied
            else:
                expected = s * self.spec.gain
            same = [(t[r.start:r.stop] == (expected if expected.ndim == 0 else
                                         expected[r.start:r.stop])).all() for r in spans]
            sample['device_scale_equal'] = bool(torch.stack(same).all().item())
            self.pending[paths] = dict(step=step, consumers=list(paths), rows=[r.rows for r in edges],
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
        return dict(schema=PROFILE, mode=self.spec.mode, generation=self.generation,
                    samples=list(self.closed.values()), error=self.error, pending=len(self.pending),
                    measurement_only=True, qualification_granted=False)
