"""Reduced precision on the activation input. Never round the up branch or the product."""
import torch

from .primitives import mantissa
from .quant_squeeze import validate_spans
from .quant_squeeze_v2 import _hash, require


def leading_bit(raw):
    """Keep one significant bit, truncating the magnitude toward zero.

    Integer Gate-Up is before fused dequantization. A float cast could round
    2**k-1 up to 2**k for large accumulators. Stay in the integer domain.
    """
    require(raw.dtype == torch.int32, 'GATE_INT32')
    smallest = raw == torch.iinfo(torch.int32).min
    magnitude = torch.where(smallest, torch.zeros_like(raw), raw).abs()
    for shift in (1, 2, 4, 8, 16):
        magnitude = torch.bitwise_or(magnitude, torch.bitwise_right_shift(magnitude, shift))
    bit = magnitude - torch.bitwise_right_shift(magnitude, 1)
    return torch.where(smallest, raw, torch.where(raw < 0, -bit, bit))


def reduce_gate(x, spans, contract, *, sample=False):
    """The adapter proves the exact dtype, pair order and intended reader."""
    require(contract.mode == 'gate_precision' and type(contract.gain) is int
            and contract.gain == 1, 'GATE_CONTRACT')
    require(x.ndim == 2 and x.shape[1] > 0 and x.shape[1] % 2 == 0
            and x.dtype in (torch.bfloat16, torch.int32), 'GATE_PAIR')
    validate_spans(spans, len(x))
    middle = x.shape[1] // 2
    work = x.clone()
    changed = changed_rows = valid = 0
    segments = []
    for part in spans:
        region = slice(part.start, part.stop)
        gate, up = x[region, :middle], x[region, middle:]
        if x.dtype == torch.bfloat16:
            require(bool(torch.isfinite(x[region]).all().item()), 'GATE_NONFINITE')
            y = mantissa(gate, contract.gain-1)
        else:
            y = leading_bit(gate)
        work[region, :middle].copy_(y)
        difference = gate != y
        n = int(difference.sum().item())
        rows = int(difference.any(dim=1).sum().item())
        changed += n
        changed_rows += rows
        valid += len(gate)
        if sample:
            before = _hash(up)
            after = _hash(work[region, middle:])
            require(before == after and _hash(work[region, :middle]) == _hash(y),
                    'GATE_UNCHANGED_UP')
            segments.append(dict(start=part.start, stop=part.stop, changed=n, changed_rows=rows,
                                 gate=_hash(gate), used=_hash(y), up=before, up_after=after))
    metrics = dict(changed=changed, changed_rows=changed_rows, valid_rows=valid, width=middle,
                   input_dtype=str(x.dtype), significant_bits=contract.gain)
    if sample:
        metrics.update(segments=segments)
    return (work if changed else x), metrics

def dispatch_rows(frame, *, rows, mode, metadata, tp, member, prepared=None):
    """Map validated scheduler rows to the actual shared expert input.

    Both reviewed shared expert implementations pad at the end then split in
    process group order. A member containing only padding must not modify it.
    """
    from .quant_squeeze import Span
    from .quant_squeeze_join import local_spans
    require(all(type(x) is int and x>0 for x in (rows,tp)) and
            type(member) is int and 0<=member<tp,'GATE_GROUP')
    if mode=='TENSOR_PARALLEL':
        require(metadata is None,'GATE_UNEXPECTED_SLICE')
        total,start=rows,0
    elif mode=='SHARED_EXPERT_DATA_PARALLEL_ONLY':
        require(type(metadata) is tuple and len(metadata)==2 and
                all(type(v) is int for v in metadata),'GATE_SLICE')
        total,pad=metadata
        require(tp>1 and total>0 and pad==(-total)%tp and rows*tp==total+pad,
                'GATE_GEOMETRY')
        start=member*rows
    else:
        raise ValueError('GATE_UNKNOWN_PARALLEL_MODE')
    if prepared is None:
        spans=local_spans(*frame,total)
    else:
        spans,physical=prepared
        require(physical==total,'GATE_RUNNER_EXTENT')
    end=min(start+rows,total)
    local=tuple(Span(s.sequence,max(start,s.start)-start,min(end,s.stop)-start)
                for s in spans if max(start,s.start)<min(end,s.stop))
    if local:
        validate_spans(local,rows)
    return spans,local,start,total
