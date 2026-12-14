"""Qwen4 row 37. Change rounding only, keep the actual activation scale."""
import torch

def floor_only(x,q,ps):
    assert x.ndim==2 and x.shape==q.shape and q.dtype==torch.int8
    assert ps.numel()==q.shape[0] and torch.isfinite(ps).all().item() and (ps>0).all().item()
    raw=x.float()/ps.float().reshape(-1,1)
    assert torch.isfinite(raw).all().item()
    nearest=raw.round().clamp(-128,127).to(q.dtype)
    down=raw.floor().clamp(-128,127).to(q.dtype)
    # Retain actual native codes when the source is not equivalent to round-to-nearest.
    eligible=nearest==q
    return torch.where(eligible,down,q),int((~eligible).sum().item())
