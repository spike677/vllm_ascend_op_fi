"""Read-only diagnostics for the approved activation roundtrip; no injection."""
def summarize(original, actual, maximum_samples=8):
    import torch
    b=original.detach().cpu().float();f=actual.detach().cpu().float()
    if b.shape!=f.shape:raise ValueError('ROUNDTRIP_SHAPE_MISMATCH')
    finite=torch.isfinite(b)&torch.isfinite(f)
    changed=(b!=f)&finite
    limits=torch.finfo(torch.float16)
    tiny=b.abs()<limits.tiny
    overflow=b.abs()>limits.max
    regular=torch.isfinite(b)&~tiny&~overflow
    reference=original.detach().cpu().to(torch.float16).to(original.dtype).float()
    ref_equal=(reference==f)|(torch.isnan(reference)&torch.isnan(f))
    samples=[]
    for i in changed.flatten().nonzero().flatten()[:maximum_samples].tolist():
        samples.append(dict(index=i,before=float(b.flatten()[i]),after=float(f.flatten()[i]),
            absolute_error=float((b.flatten()[i]-f.flatten()[i]).abs())))
    return dict(elements=b.numel(),changed_finite=int(changed.sum()),
        changed_below_fp16_normal=int((changed&tiny).sum()),
        changed_in_fp16_normal_range=int((changed&regular).sum()),
        original_above_fp16_max=int((overflow&torch.isfinite(b)).sum()),
        produced_nonfinite=int((torch.isfinite(b)&~torch.isfinite(f)).sum()),
        cpu_roundtrip_exact=bool(ref_equal.all()),samples=samples,
        full_activations_persisted=False)
