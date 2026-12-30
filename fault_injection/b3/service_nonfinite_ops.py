"""Projection-output substitutions, including a finite-input FP16 range test."""
import torch

from .primitives import nonfinite_row
from .quant_squeeze_v2 import _hash, require


def check_rows(tensor, rows):
    require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16
            and tensor.ndim == 2 and tensor.shape[1] > 0, 'NONFINITE_LAYOUT')
    require(type(rows) is tuple and all(type(r) is int and 0 <= r < len(tensor) for r in rows)
            and len(rows) == len(set(rows)), 'NONFINITE_ROW_MAPPING')


def natural_overflow(source, evidence):
    """Use actual valid values as the addends of a bounded FP16 baddbmm.

    Both multiplier tensors are finite and exactly representable. The single
    nonzero term is 384*256. Narrowing the *result* crosses the format limit.
    """
    require(source.ndim==1 and len(source)>0 and source.dtype in (
            torch.bfloat16,torch.float16,torch.float32), 'NONFINITE_ADDEND')
    output=torch.empty_like(source)
    low,high=float('inf'),-float('inf')
    for values,dst in zip(source.split(4096),output.split(4096),strict=True):
        lo,hi=_overflow_part(values,dst)
        low,high=min(low,lo),max(high,hi)
    evidence.update(operation='baddbmm',dtype='float16',finite_inputs=True,
                    wide_min=low,wide_max=high,product=384*256,overflow_rows=len(source))
    return output


def _overflow_part(source,dst):
    require(bool(torch.isfinite(source.half()).all()),'NONFINITE_ADDEND')
    a=source.new_zeros((1,len(source),16),dtype=torch.float16)
    b=source.new_zeros((1,16,16),dtype=torch.float16)
    a[:,:,0]=384
    b[:,0,:]=256
    c=source.half().reshape(1,-1,1).expand(-1,-1,16).contiguous()
    wide=torch.baddbmm(c.float(),a.float(),b.float())
    narrow=torch.baddbmm(c,a,b)
    require(narrow.dtype==torch.float16 and wide.dtype==torch.float32 and
            bool((torch.isfinite(wide)&(wide>65504)&torch.isposinf(narrow)).all()),
            'NONFINITE_FP16_RANGE')
    dst.copy_(narrow[0,:,0])
    return float(wide.min()),float(wide.max())


def substitute(original, rows, *, arithmetic=None):
    """One feature per selected row. The caller supplies only confirmed valid positions."""
    check_rows(original, rows)
    if not rows:
        return original
    index = list(rows)
    source = original[index, 0]
    require(bool(torch.isfinite(source).all().item()), 'NONFINITE_PREEXISTING')
    result = original.clone()
    # The original primitive operates on a full row. Its entire input here is
    # just the chosen features, never a padded row of the projection.
    if arithmetic is None:
        result[index, 0] = nonfinite_row(source.reshape(1, -1)).reshape(-1)
    else:
        result[index, 0] = natural_overflow(source,arithmetic)
    return result


def confirm(original, observed, rows, *, sample=False):
    """Compare the unmodified result with the actual downstream operand."""
    check_rows(original, rows)
    check_rows(observed, rows)
    require(observed.device == original.device and observed.shape == original.shape,
            'NONFINITE_RECEIVER_SHAPE')
    if not rows:
        require(torch.equal(original.view(torch.int16), observed.view(torch.int16)),
                'NONFINITE_EMPTY_WRITE')
        return None
    index = list(rows)
    before, after = original[index, 0], observed[index, 0]
    changed = (observed.view(torch.int16) != original.view(torch.int16)).sum()
    require(bool(torch.isfinite(before).all().item()) and bool(torch.isposinf(after).all().item())
            and int(changed.item()) == len(rows), 'NONFINITE_RECEIVER_DELTA')
    facts = dict(valid_rows=len(rows), changed=len(rows), feature=0,
                 original_finite=True, positive_infinity=True, nontarget_exact=True)
    if sample:
        facts.update(rows=len(original), valid=index, width=original.shape[1],
                     before=_hash(before), after=_hash(after),
                     original=_hash(original), received=_hash(observed))
    return facts
