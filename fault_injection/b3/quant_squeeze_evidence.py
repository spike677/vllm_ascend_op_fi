"""Validation-only diagnostics for D032. Never attach or invoke an operator here."""
from collections import Counter
import hashlib
from .quant_squeeze import validate_spans


def _hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def _summary(s):
    return {'min':float(s.min()), 'max':float(s.max()), 'codes':int(s.unique().numel()), 'digest':_hash(s)}


def _metrics(x, q0, s0, q1, s1, mode):
    # Work on one request on CPU. Count only new collisions between formerly
    # distinct codes in the same token. Do not pool codes across token scales.
    t, width = x.shape
    before = q0.float() * s0.reshape(t, 1)
    after = q1.float() * s1.reshape(t, 1)
    mask = x.new_ones(x.shape).bool()
    if mode == 'outlier':
        mask.scatter_(1, x.abs().argmax(dim=1, keepdim=True), False)
    diff0 = (x - before)[mask].abs()
    diff1 = (x - after)[mask].abs()
    if diff0.numel() == 0:
        raise ValueError('D032_NO_NORMAL_ELEMENTS')
    a, b = q0[mask], q1[mask]
    merged = 0
    for old, new, valid in zip(q0, q1, mask):
        oc, nc = old[valid].tolist(), new[valid].tolist()
        groups = Counter(nc)
        pairs = Counter(zip(oc, nc))
        merged += (sum(n*(n-1) for n in groups.values()) -
                   sum(n*(n-1) for n in pairs.values())) // 2
    return dict(tokens=t, columns=width, normal_elements=diff0.numel(),
                scale_before=_summary(s0), scale_used=_summary(s1),
                scale_changes=int((s0!=s1).sum()), code_changes=int((q0!=q1).sum()),
                normal_code_changes=int((a!=b).sum()),
                zeros_before=int((a==0).sum()), zeros_used=int((b==0).sum()),
                occupied_before=a.unique().numel(), occupied_used=b.unique().numel(),
                merged_normal_pairs=merged, mae_before=float(diff0.mean()),
                mae_used=float(diff1.mean()), max_abs_before=float(diff0.max()), max_abs_used=float(diff1.max()),
                q_before=_hash(q0), q_used=_hash(q1))


def measure(x, q, scale, new_q, new_scale, spans, spec):
    """One bounded sample. Request IDs stay in the local frame, not the report."""
    spans = tuple(spans)
    validate_spans(spans, x.shape[0])
    per_request = []
    for ordinal, r in enumerate(spans):
        args = [v[r.start:r.stop].detach().cpu() for v in (x, q, scale, new_q, new_scale)]
        row = _metrics(args[0].float(), *args[1:], spec.mode)
        per_request.append(dict(ordinal=ordinal,start=r.start,stop=r.stop,**row))
    return dict(mode=spec.mode, gain=spec.gain, per_request=per_request,
                n_requests=len(spans), n_tokens=sum(r.stop-r.start for r in spans),
                transfer_only=spec.mode=='transfer_only', consumer_proven=False,
                recovery_proven=False, qualification_granted=False)
