"""Raw, pickle-free full tensor evidence and explicit finite/nonfinite comparisons."""
import hashlib
from pathlib import Path


def save_raw(root, rank, stage, request, forward_kind, name, raw, fingerprint):
    path=Path(root)/'tensors'/('rank'+str(rank))/stage/(str(request)+'-'+forward_kind+'-'+name+'.bin')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(raw)
    assert hashlib.sha256(raw).hexdigest()==fingerprint['sha256']
    return dict(path=str(path.relative_to(root)),rank=rank,stage=stage,request_index=request,forward_kind=forward_kind,tensor=name,bytes=len(raw),**fingerprint)


def decode(raw,dtype):
    import numpy as np
    if dtype=='torch.bfloat16':return (np.frombuffer(raw,dtype='<u2').astype(np.uint32)<<16).view(np.float32)
    return np.frombuffer(raw,dtype={'torch.float16':'<f2','torch.float32':'<f4','torch.float64':'<f8'}[dtype])


def compare(raw_normal,raw_fault,metadata):
    import numpy as np
    dtype=metadata['dtype'];a=decode(raw_normal,dtype);b=decode(raw_fault,dtype)
    assert a.shape==b.shape
    finite=np.isfinite(a)&np.isfinite(b)
    equal=(a==b)|(np.isnan(a)&np.isnan(b))
    delta=np.abs(a[finite].astype(np.float64)-b[finite].astype(np.float64))
    width={'torch.bfloat16':2,'torch.float16':2,'torch.float32':4,'torch.float64':8}[dtype]
    byte_changes=np.any(np.frombuffer(raw_normal,dtype=np.uint8).reshape(-1,width)!=np.frombuffer(raw_fault,dtype=np.uint8).reshape(-1,width),axis=1)
    def counts(v):return dict(nan=int(np.isnan(v).sum()),positive_inf=int(np.isposinf(v).sum()),negative_inf=int(np.isneginf(v).sum()))
    maximum=float(delta.max()) if delta.size else None;mean=float(delta.mean()) if delta.size else None
    return dict(elements=int(a.size),shape=metadata['shape'],dtype=dtype,bytes_equal=raw_normal==raw_fault,
        changed_elements=int((~equal).sum()),bit_changed_elements=int(byte_changes.sum()),
        max_abs_diff=maximum if finite.all() else None,mean_abs_diff=mean if finite.all() else None,
        difference_defined_over_all_elements=bool(finite.all()),nonfinite_difference_note=None if finite.all() else 'Absolute differences involving NaN/Inf are not a finite error measure; null is not zero.',
        finite_pairs=int(finite.sum()),finite_pair_max_abs_diff=maximum,finite_pair_mean_abs_diff=mean,
        normal_nonfinite=counts(a),fault_nonfinite=counts(b))
