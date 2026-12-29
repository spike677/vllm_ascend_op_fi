"""Evidence at projection boundaries. Deliberately no accumulator diagnosis."""
import torch

from .quant_squeeze_v2 import require
from .service_matmul_ops import cancellation_vectors, directions


def verify_pair(left, right, plan, *, grouped):
    """Compare complete live operands without creating a second full-size weight."""
    require(type(grouped) is bool and left.ndim == right.ndim == (3 if grouped else 2)
            and left.dtype == right.dtype == torch.bfloat16 and left.device == right.device
            and left.is_contiguous() and right.is_contiguous()
            and left.numel() and right.numel() and left.shape[-1] == plan.k,
            'RANGE_REFERENCE_GEOMETRY')
    a, b = cancellation_vectors(plan, device=left.device)
    require(torch.equal(left, a.expand_as(left)), 'RANGE_LEFT_DRIFT')
    if grouped:
        require(right.shape[:2] == (left.shape[1],plan.k), 'RANGE_RIGHT_AXES')
        rows = right.transpose(1,2).unbind(0)
    else:
        require(right.shape[1] == plan.k, 'RANGE_RIGHT_AXES')
        rows = (right,)
    for group in rows:
        for chunk in group.split(max(1, (1 << 20)//plan.k)):
            require(torch.equal(chunk, b.expand_as(chunk)), 'RANGE_RIGHT_DRIFT')
    signs = directions(plan)
    require(sum(signs)==0, 'RANGE_UNBALANCED')
    return dict(k=plan.k, exponent=plan.exponent, pattern=plan.pattern,
                product_exponent=2*plan.exponent, operands_verified=True,
                exact_dot=0, reference_prefix_exceeds_fp32=plan.reference_overflow)


def boundary_counts(value):
    """Do not replace NaN or infinities with zeros when comparing stages."""
    require(isinstance(value,torch.Tensor) and value.layout==torch.strided
            and value.dtype in (torch.float16,torch.bfloat16,torch.float32)
            and value.numel()>0, 'RANGE_RESULT_TYPE')
    pos,neg,nan,nz=torch.stack([torch.isposinf(value).sum(), torch.isneginf(value).sum(),
                               torch.isnan(value).sum(), (value!=0).sum()]).cpu().tolist()
    bad=pos+neg+nan
    return dict(shape=list(value.shape),dtype=str(value.dtype),positive_inf=pos,
                negative_inf=neg,nan=nan,finite_nonzero=nz-bad,
                zeros=value.numel()-nz,nonfinite=bad)


def classify_outputs(baseline, local, received, *, transport):
    """Record the earliest visible nonfinite boundary, with no causal shortcut.

    The caller supplies the matching live rows and local slice. A reduce
    path must also be checked against the other members outside this function.
    """
    require(transport in ('gather_slice','sum') and
            baseline.shape==local.shape==received.shape and
            baseline.dtype==local.dtype==received.dtype and
            baseline.device==local.device==received.device,'RANGE_RESULT_GEOMETRY')
    reference=boundary_counts(baseline)
    require(not reference['nonfinite'],'RANGE_BASELINE_NONFINITE')
    if transport=='gather_slice':
        require(torch.equal(local.contiguous().view(torch.uint8),
                            received.contiguous().view(torch.uint8)), 'RANGE_GATHER_BITS')
    before,after=boundary_counts(local),boundary_counts(received)
    seen=('local_output' if before['nonfinite'] else
          'after_sum' if after['nonfinite'] else None)
    return dict(first_nonfinite=seen,local=before,received=after,
                baseline=reference,transport=transport,accumulator_proven=False)
