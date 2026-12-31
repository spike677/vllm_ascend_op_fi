"""Full-K operand construction for a previously identified dense projection.

The caller owns the live-row map and memory reservation. Inactive rows
use a zero left operand. No weight, input or output is modified here. This does not attest an accumulator type.
"""
import torch

from .quant_squeeze_v2 import require
from .service_matmul_layout import operands
from .service_matmul_ops import Cancellation, cancellation_vectors


def live_runs(rows, tokens):
    """Validate the prepared token order once and coalesce adjacent rows."""
    require(isinstance(rows, tuple) and 0 < len(rows) <= tokens, 'RANGE_PARTIAL_ROWS')
    runs = []
    start = end = 0
    for row in rows:
        require(type(row) is int and end <= row < tokens, 'RANGE_PARTIAL_ROWS')
        if row != end:
            if start < end:
                runs.append(slice(start, end))
            start = row
        end = row + 1
    runs.append(slice(start, end))
    return runs


def private_inputs(x, weight, plan, *, grouped, storage_format, live_rows,
                   available_bytes):
    layout = operands(x, weight, grouped=grouped, storage_format=storage_format)
    require(isinstance(plan, Cancellation) and plan.k == layout.k, 'RANGE_PLAN_INPUT')
    runs = live_runs(live_rows, layout.tokens)
    # One compact pair plus BF16 input, sign and scaled direction vectors.
    # The adapter must reserve projection output and operator workspace separately.
    needed = 2 * (x.numel() + weight.numel() + 3 * layout.k)
    require(type(available_bytes) is int and available_bytes >= needed, 'RANGE_PRIVATE_BUDGET')
    a, b = cancellation_vectors(plan, device=x.device)
    # materialize: even a one-row expansion must not retain a broadcast stride
    if len(live_rows) == layout.tokens:
        left = a.expand_as(x).clone(memory_format=torch.contiguous_format)
    else:
        left = torch.zeros_like(x, memory_format=torch.contiguous_format)
        for run in runs:
            left[run].copy_(a.expand_as(left[run]))
    base = b.view(1, layout.k, 1) if grouped else b
    right = base.expand_as(weight).clone(memory_format=torch.contiguous_format)
    private = operands(left, right, grouped=grouped, storage_format=storage_format)
    require((private.tokens, private.groups, private.k, private.columns) ==
            (layout.tokens, layout.groups, layout.k, layout.columns)
            and private.input_backing == left.numel()*2
            and private.weight_backing == right.numel()*2
            and left.stride() == x.stride() and right.stride() == weight.stride()
            and left.storage_offset() == right.storage_offset() == 0,
            'RANGE_PRIVATE_GEOMETRY')
    require(len({t.untyped_storage().data_ptr() for t in (left, right, x, weight)}) == 4,
            'RANGE_PRIVATE_ALIAS')
    return left, right
