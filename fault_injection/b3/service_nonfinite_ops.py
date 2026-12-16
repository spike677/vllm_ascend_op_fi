"""Private projection-output substitutions. No claim about intermediate arithmetic."""
import torch

from .primitives import nonfinite_row
from .quant_squeeze_v2 import _hash, require


def check_rows(tensor, rows):
    require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16
            and tensor.ndim == 2 and tensor.shape[1] > 0, 'NONFINITE_LAYOUT')
    require(type(rows) is tuple and all(type(r) is int and 0 <= r < len(tensor) for r in rows)
            and len(rows) == len(set(rows)), 'NONFINITE_ROW_MAPPING')


def substitute(original, rows):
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
    result[index, 0] = nonfinite_row(source.reshape(1, -1)).reshape(-1)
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
