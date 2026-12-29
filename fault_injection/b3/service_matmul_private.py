"""Full-K operand construction for a previously identified dense projection.

The caller owns the live-row map and memory reservation. Both operating views
are replaced in full, so an incomplete cover is not a safe pick. No weight,
input or output is modified here. This does not attest an accumulator type.
"""
import torch

from .quant_squeeze_v2 import require
from .service_matmul_layout import operands
from .service_matmul_ops import Cancellation, cancellation_vectors


def private_inputs(x, weight, plan, *, grouped, storage_format, live_rows,
                   available_bytes):
    layout = operands(x, weight, grouped=grouped, storage_format=storage_format)
    require(isinstance(plan, Cancellation) and plan.k == layout.k, 'RANGE_PLAN_INPUT')
    require(isinstance(live_rows, tuple) and all(type(i) is int for i in live_rows)
            and len(live_rows) == layout.tokens
            and all(i == row for i, row in enumerate(live_rows)), 'RANGE_PARTIAL_ROWS')
    # One compact pair plus BF16 input, sign and scaled direction vectors.
    # The adapter must reserve projection output and operator workspace separately.
    needed = 2 * (x.numel() + weight.numel() + 3 * layout.k)
    require(type(available_bytes) is int and available_bytes >= needed, 'RANGE_PRIVATE_BUDGET')
    a, b = cancellation_vectors(plan, device=x.device)
    # materialize: even a one-row expansion must not retain a broadcast stride
    left = a.expand_as(x).clone(memory_format=torch.contiguous_format)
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
