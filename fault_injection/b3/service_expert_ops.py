"""Token-axis operations for eager MoE. Positions are decoder inputs, never batch offsets."""
import torch

from .quant_squeeze import validate_spans
from .quant_squeeze_v2 import _hash, require


def mlp_rows(source, positions, spans, contract, *, sample=False):
    """Replace selected BF16 rows in the HC operand without changing its producer."""
    require(contract.mode == 'mlp_rows' and type(contract.gain) is int and contract.gain >= 2,
            'MLP_CONTRACT')
    require(source.ndim == 2 and source.dtype == torch.bfloat16 and source.shape[1] > 0,
            'MLP_LAYOUT')
    n = len(source)
    validate_spans(spans, n)
    require(isinstance(positions, torch.Tensor) and positions.dtype in (torch.int32, torch.int64)
            and positions.shape in ((n,), (3, n)) and positions.device == source.device,
            'MLP_POSITIONS')
    changed = selected = valid = 0
    witnesses = []
    operand = source.clone()
    for span in spans:
        sl = slice(span.start, span.stop)
        pos = positions[..., sl].reshape(-1, span.stop-span.start)
        # MRoPE only establishes the scalar position for text when the axes agree.
        require(bool((pos == pos[0]).all().item()) and int(pos[0, 0].item()) >= 0 and
                bool(((pos[0, 1:]-pos[0, :-1]) == 1).all().item()), 'MLP_POSITION_AXIS')
        mask = (pos[0] % contract.gain == 0).unsqueeze(1)
        before = source[sl]
        require(torch.isfinite(before).all().item(), 'MLP_NONFINITE')
        after = torch.where(mask, torch.zeros_like(before), before)
        count = int(mask.sum().item())
        changed_here = int(((after != before).any(dim=1)).sum().item())
        changed += changed_here
        selected += count
        valid += len(before)
        operand[sl].copy_(after)
        if sample:
            # Check the copy consumed by HC, not the temporary used to produce it.
            got = operand[sl]
            require(torch.where(mask, got == 0, got == before).all().item(), 'MLP_MASK')
            witnesses.append(dict(start=span.start, stop=span.stop, first=int(pos[0, 0].item()),
                                  last=int(pos[0, -1].item()), selected=count, changed=changed_here,
                                  kept_nonzero=int(((before!=0).any(dim=1) & ~mask[:,0]).sum().item()),
                                  source=_hash(before), operand=_hash(got)))
    metrics = dict(changed=changed, changed_rows=changed, selected_rows=selected, valid_rows=valid,
                   kept_rows=valid-selected, stride=contract.gain)
    if sample:
        metrics['segments'] = witnesses
    return operand if changed else source, metrics
