"""Local arithmetic controls on private operands, without a collective.

Only used in an isolated projection survey. These computations have no
business reader. In particular a nonfinite count is not a fault receipt.
"""
import torch

from .quant_squeeze_v2 import require
from .service_matmul_layout import operands
from .service_matmul_ops import cancellation, directions
from .service_matmul_private import private_inputs
from .service_matmul_result import boundary_counts, verify_pair
from .service_matmul_trace import ProjectionTrace


def controls(k):
    primary=cancellation(k,pattern='half')
    cases=[('half',primary.exponent-1)]
    cases.extend((pat,primary.exponent) for pat in
                 ('half','block1024','block512','block256','alternating'))
    seen=set()
    for pattern,exp in cases:
        plan=cancellation(k,pattern=pattern,exponent=exp)
        key=exp,directions(plan)
        if key not in seen:
            seen.add(key)
            yield plan


def _one(x, weight, plan, *, available, actual, op, storage_format, live_rows):
    """Drop all operand and result references before the next allocation."""
    a,b=private_inputs(x,weight,plan,grouped=False,storage_format=storage_format,
                       live_rows=live_rows,available_bytes=available)
    checked=verify_pair(a,b,plan,grouped=False)
    with ProjectionTrace(a,b,storage_format=storage_format) as watch:
        y=op(a,b)
    proof=watch.review(y,linear_op=op if op is not torch.ops.aten.linear.default else None)
    require(proof.get('dispatch')==actual['dispatch'] and
            proof.get('weight_view')==actual.get('weight_view')=='direct'
            and proof['output']['shape']==actual['output']['shape']
            and proof['output']['dtype']==actual['output']['dtype'], 'RANGE_PROBE_DISPATCH')
    return dict(**checked,dispatch=proof['dispatch'],observed=boundary_counts(y))


def local_controls(x,weight,local,actual,*,linear_op,storage_format,live_rows,free_bytes):
    """Refuse an unknown dispatch, partial row mapping, or unbudgeted copy."""
    layout=operands(x,weight,grouped=False,storage_format=storage_format)
    require(actual.get('layout') and not actual['bias'] and actual['weight_view']=='direct'
            and actual['input']['shape']==list(x.shape) and actual['weight']['shape']==list(weight.shape)
            and actual['output']['shape']==list(local.shape)
            and actual['weight']['backing_bytes']==layout.weight_backing,
            'RANGE_PROBE_LAYOUT')
    if actual['dispatch']=='aten.linear.default':
        op=torch.ops.aten.linear.default
    else:
        require(actual['dispatch']=='vllm.unquantized_gemm.default' and
                linear_op is not None and str(linear_op)==actual['dispatch'],'RANGE_PROBE_OP')
        op=linear_op
    baseline=boundary_counts(local)
    require(not baseline['nonfinite'],'RANGE_BASELINE_NONFINITE')
    # Independent 2 GiB reserve and separate output allowance. Original storage
    # limits (512 MiB each) still apply. Only one pair is live at a time.
    reserve=(2<<30)+layout.output_elements*local.element_size()
    require(type(free_bytes) is int and free_bytes>reserve, 'RANGE_PROBE_SPACE')
    rows=[_one(x,weight,plan,available=free_bytes-reserve,actual=actual,op=op,
               storage_format=storage_format,live_rows=live_rows) for plan in controls(layout.k)]
    return dict(baseline=baseline, free_bytes=free_bytes, reserve=reserve, controls=rows,
                business_consumed=False, native_proven=False, accumulator_proven=False)
