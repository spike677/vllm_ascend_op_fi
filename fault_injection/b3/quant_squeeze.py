"""D032 transforms at the input to a real per-token INT8 matmul.

The execution adapter supplies scheduler spans and the exact dynamic quantization
pair consumed by this projection. There is no request selector and no mutation
of the producer's tensors. Evidence and authorization stay outside this module.
"""
from dataclasses import dataclass
import math
import torch
from .primitives import activation_quant

SHARED = frozenset(('shared_int8', 'shared_7'))
SCALED = frozenset(('requant_scale', 'outlier', 'transfer_only'))
VARIANTS = SHARED | SCALED | {'control'}


@dataclass(frozen=True)
class Squeeze:
    mode: str
    gain: float = 1.0

    def __post_init__(self):
        if self.mode not in VARIANTS:
            raise ValueError('D032_VARIANT')
        if type(self.gain) not in (int, float) or not math.isfinite(self.gain):
            raise ValueError('D032_GAIN')
        if self.mode in SCALED:
            if self.gain <= 1 or self.gain > 256:
                raise ValueError('D032_GAIN')
        elif self.gain != 1:
            raise ValueError('D032_UNUSED_GAIN')


@dataclass(frozen=True)
class Span:
    """One contiguous nonempty run of valid local rows supplied by the scheduler."""
    sequence: str
    start: int
    stop: int


def validate_spans(spans, rows):
    if not spans:
        raise ValueError('D032_MISSING_SCHEDULE')
    prev, seen = 0, set()
    for item in spans:
        if not isinstance(item, Span) or type(item.sequence) is not str or not item.sequence:
            raise ValueError('D032_SEQUENCE')
        if (item.sequence in seen or type(item.start) is not int or type(item.stop) is not int
                or not prev <= item.start < item.stop <= rows):
            raise ValueError('D032_AMBIGUOUS_ROWS')
        seen.add(item.sequence)
        prev = item.stop


def _layout(x, q, scale):
    if not all(isinstance(t, torch.Tensor) for t in (x, q, scale)):
        raise ValueError('D032_MISSING_DYNAMIC_PAIR')
    if (x.ndim != 2 or not x.numel() or x.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or x.shape != q.shape or q.dtype != torch.int8 or scale.dtype != torch.float32
            or scale.shape not in ((x.shape[0],), (x.shape[0], 1))
            or not x.device == q.device == scale.device):
        raise ValueError('D032_LAYOUT')
    if not all(t.is_contiguous() for t in (x, q, scale)):
        raise ValueError('D032_NONCONTIGUOUS')


def shared_codes(x,spec):
    """Produce one batch scale and corresponding INT8 rows from the valid source."""
    if not isinstance(spec,Squeeze) or spec.mode!='shared_int8' or x.ndim!=2 or not x.numel():
        raise ValueError('D032_SHARED_SOURCE')
    xf=x.float()
    peak=xf.abs().amax()/127
    if not (torch.isfinite(peak)&(peak>0)).item():
        raise ValueError('D032_INVALID_RESULT_SCALE')
    return torch.round(xf/peak.expand(len(xf),1).contiguous()).clamp(-128,127).to(torch.int8),peak


def _encode(x, q, scale, spec):
    xf = x.float()
    if not torch.isfinite(xf).all().item() or not (torch.isfinite(scale) & (scale > 0)).all().item():
        raise ValueError('D032_SOURCE_NOT_FINITE_OR_ZERO_SCALE')
    if spec.mode == 'control':
        return q, scale
    if spec.mode == 'shared_7':
        # Preserve the exact strong variant shipped with the Qwen4 field kit.
        nq, ns = activation_quant(x, scale, 'batch')
    else:
        if spec.mode == 'shared_int8':
            codes,peak=shared_codes(xf,spec)
            return codes,peak.expand_as(scale).contiguous()
        elif spec.mode == 'outlier':
            # One controlled extremum per valid token. All other input values stay intact.
            index = xf.abs().argmax(dim=1, keepdim=True)
            peak = xf.gather(1, index) * spec.gain
            xf = xf.scatter(1, index, peak)
            ns = (peak.abs() / 127).reshape_as(scale)
        else:
            ns = scale * spec.gain
        if not (torch.isfinite(ns) & (ns > 0)).all().item():
            raise ValueError('D032_INVALID_RESULT_SCALE')
        if spec.mode == 'transfer_only':
            return q, ns
        nq = torch.round(xf / ns.reshape(-1, 1)).clamp(-128, 127).to(torch.int8)
    if not (torch.isfinite(ns) & (ns > 0)).all().item():
        raise ValueError('D032_INVALID_RESULT_SCALE')
    return nq, ns


def transform(x, q, scale, spans, spec):
    """Return private QMM operands and a skip reason, preserving padding exactly."""
    if not isinstance(spec, Squeeze):
        raise ValueError('D032_UNREVIEWED_VARIANT')
    _layout(x, q, scale)
    spans = tuple(spans)
    validate_spans(spans, x.shape[0])
    if spec.mode in SHARED and len(spans) < 2:
        return q, scale, 'NOT_CO_SCHEDULED'
    if spec.mode == 'control':
        return q, scale, 'CONTROL'
    count = sum(r.stop - r.start for r in spans)
    if count == x.shape[0]:
        nq, ns = _encode(x, q, scale, spec)
    else:
        def pack(t):
            return torch.cat([t[r.start:r.stop] for r in spans], dim=0)
        changed, updated = _encode(pack(x), pack(q), pack(scale), spec)
        nq = q if spec.mode == 'transfer_only' else q.clone()
        ns = scale.clone()
        lo = 0
        for r in spans:
            end = lo + r.stop - r.start
            if nq is not q:
                nq[r.start:r.stop] = changed[lo:end]
            ns[r.start:r.stop] = updated[lo:end]
            lo = end
    return nq, ns, None
