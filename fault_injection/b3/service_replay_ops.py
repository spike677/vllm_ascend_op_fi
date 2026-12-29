"""Recompute a visible causal row. The adapters supply ordered, valid keys only."""
import math

import torch

from fault_injection.engines.attention import replay_first_key_group
from .quant_squeeze_v2 import require


def replay_row(q, keys, values, native, *, scale, group_size, sink=None):
    """A logical key group, independent of the native kernel's task partition.

    The return value is private. The caller must first verify physical pages,
    the causal or sparse order, the requested position and the real reader.
    """
    require(all(isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16
                and t.device == q.device for t in (q, keys, values, native))
            and native.shape == q.shape and q.ndim == 2 and keys.shape == values.shape
            and keys.ndim == 3 and keys.shape[2] == q.shape[1]
            and type(group_size) is int and 0 < group_size < len(keys)
            and type(scale) in (float, int) and math.isfinite(scale) and scale > 0,
            'MASS_INPUT')
    require(sink is None or (isinstance(sink, torch.Tensor) and sink.dtype == torch.float32
            and sink.shape == q.shape[:1] and sink.device == q.device), 'MASS_SINK')
    require(all(torch.isfinite(t).all().item() for t in (native, q, keys, values)), 'MASS_FINITE')
    pair = replay_first_key_group(q, keys, values, scale=scale, block_size=group_size, sinks=sink)
    require(all(torch.isfinite(t).all().item() for t in pair)
            and (pair.denominator > 0).all().item()
            and (pair.fault_denominator >= pair.denominator).all().item()
            and (pair.fault_denominator > pair.denominator).any().item(), 'MASS_NORMALIZER')
    return pair


def evidence(pair, native):
    """Compare with the native result separately from the shared-product control."""
    def delta(a, b):
        gap = (a.float() - b.float()).abs()
        return dict(count=int((gap > 0).sum().item()), maximum=float(gap.amax().item()),
                    l1=float(gap.sum().item()))

    return dict(normal_to_native=delta(pair.normal, native),
                replay_to_normal=delta(pair.fault, pair.normal),
                replay_to_native=delta(pair.fault, native),
                denominator_heads=int((pair.fault_denominator > pair.denominator).sum().item()),
                heads=len(pair.denominator))


def row_in_span(span, positions, *, group_size, window=None):
    """Choose the earliest live row with enough *causal* keys in this step.

    The adapter must still check the actual sparse support for that row.
    """
    start, stop = span.start, span.stop
    require(type(group_size) is int and group_size > 0 and 0 <= start < stop <= len(positions)
            and (window is None or type(window) is int and window > 0), 'MASS_SPAN')
    pos = positions[start]
    require(type(pos) is int and pos >= 0 and
            list(positions[start:stop]) == list(range(pos, pos+stop-start)), 'MASS_POSITION')
    if window is not None and window <= group_size:
        return None
    index = start + max(0, group_size-pos)
    return index if index < stop else None
