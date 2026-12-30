"""Projection-output substitutions, including a finite-input FP16 range test."""
import torch

from .primitives import nonfinite_row
from .quant_squeeze_v2 import _hash, require


def check_rows(tensor, rows):
    require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16
            and tensor.ndim == 2 and tensor.shape[1] > 0, 'NONFINITE_LAYOUT')
    require(type(rows) is tuple and all(type(r) is int and 0 <= r < len(tensor) for r in rows)
            and len(rows) == len(set(rows)), 'NONFINITE_ROW_MAPPING')


def peak_columns(tensor, rows):
    """Bound scratch by taking a few vocabulary rows at a time. Argmax keeps the first tie."""
    index=torch.as_tensor(rows,device=tensor.device,dtype=torch.long)
    if not rows:
        return index
    chunk=max(1,(1<<20)//tensor.shape[1])
    return torch.cat([tensor.index_select(0,i).abs().float().argmax(1) for i in index.split(chunk)])


def features(tensor, rows, columns):
    return tensor[list(rows), columns] if columns is not None else tensor[list(rows), 0]


def natural_overflow(source, evidence):
    """Signed, finite FP16 factors derived from each peak, with no output scaling.

    Preserve peaks already in the useful operand range. Else shift their binary
    exponent into [256,512), preserving sign and significand even for tiny or
    very large BF16 values. Square the magnitude with the sign on the left.
    """
    require(source.ndim==1 and source.dtype in (torch.bfloat16,torch.float16,torch.float32),
            'NONFINITE_LAYOUT')
    output=source.clone()
    low=high=None
    count=negative=0
    for values,dst in zip(source.split(4096),output.split(4096),strict=True):
        if not len(values):
            continue
        # Only one scalar per row crosses the host boundary. FP32 frexp also
        # handles BF16 subnormals on devices which flush FP16 denormals.
        peaks=values.detach().cpu().float()
        require(bool(torch.isfinite(peaks).all()),'NONFINITE_PREEXISTING')
        mantissa,_=torch.frexp(peaks)
        mag=peaks.abs()
        factors=torch.where((mag>=256)&(mag<=65504),peaks,mantissa*512).half()
        if not bool(factors.any()):
            continue
        f=factors.to(source.device)
        # One populated K lane per batch. No literal Inf or overflowing operand.
        a=f.new_zeros((len(f),1,16))
        a[:,0,0]=f
        b=f.new_zeros((len(f),16,16))
        b[:,0,:]=f.abs().unsqueeze(1)
        c=f[:,None,None].expand(-1,1,16).contiguous()
        wide=torch.baddbmm(c.float(),a.float(),b.float())[:,0,0]
        narrow=torch.baddbmm(c,a,b)[:,0,0]
        eligible=(f!=0)&torch.isfinite(wide)&(wide.abs()>65504)&torch.isinf(narrow)
        eligible &= (narrow<0)==(f<0)
        dst.copy_(torch.where(eligible,narrow.to(values.dtype),values))
        valid=eligible.cpu()
        if not bool(valid.any()):
            continue
        absolute=wide.detach().cpu()[valid].abs()
        bottom,top=float(absolute.min()),float(absolute.max())
        low=bottom if low is None else min(low,bottom)
        high=top if high is None else max(high,top)
        count+=len(absolute)
        negative+=int((peaks[valid]<0).sum())
    evidence.update(operation='baddbmm',dtype='float16',finite_inputs=True,
                    wide_abs_min=low,wide_abs_max=high,overflow_rows=count,
                    negative=negative,positive=count-negative,skipped=len(source)-count,
                    selection='row_abs_argmax',factor='signed_peak_times_magnitude')
    if not count:
        evidence['skip']='NO_OVERFLOW'
    return output


def substitute(original, rows, *, arithmetic=None):
    """Replace at most one feature in each valid row. Leave padding and zero rows intact."""
    check_rows(original, rows)
    if not rows:
        return original
    if arithmetic is None:
        source=features(original,rows,None)
        require(bool(torch.isfinite(source).all()),'NONFINITE_PREEXISTING')
        result=original.clone()
        result[list(rows),0]=nonfinite_row(source.reshape(1,-1)).reshape(-1)
        return result
    cols=peak_columns(original,rows)
    source=features(original,rows,cols)
    replacement=natural_overflow(source,arithmetic)
    arithmetic['peak_columns']=cols[:8].tolist()
    if not arithmetic['overflow_rows']:
        return original
    result=original.clone()
    result[list(rows),cols]=replacement
    return result


def confirm(original, observed, rows, *, sample=False, arithmetic=None):
    """Verify the actual receiver, including non-target bits and each selected sign."""
    check_rows(original,rows)
    check_rows(observed,rows)
    require(observed.device==original.device and observed.shape==original.shape,
            'NONFINITE_RECEIVER_SHAPE')
    if not rows:
        require(torch.equal(original.view(torch.int16),observed.view(torch.int16)),
                'NONFINITE_EMPTY_WRITE')
        return None
    cols=peak_columns(original,rows) if arithmetic is not None else None
    before,after=(features(t,rows,cols) for t in (original,observed))
    changes=sum(int((a.view(torch.int16)!=b.view(torch.int16)).sum().item())
                for a,b in zip(original.split(max(1,(1<<20)//original.shape[1])),
                               observed.split(max(1,(1<<20)//original.shape[1])),strict=True))
    require(bool(torch.isfinite(before).all()),'NONFINITE_RECEIVER_DELTA')
    if cols is None:
        require(bool(torch.isposinf(after).all()) and changes==len(rows),'NONFINITE_RECEIVER_DELTA')
        facts=dict(feature=0,positive_infinity=True)
    else:
        hit=torch.isinf(after)
        same_bits=before.view(torch.int16)==after.view(torch.int16)
        require(bool((same_bits | (hit & (before!=0) & ((before<0)==(after<0)))).all())
                and changes==int(hit.sum())==arithmetic['overflow_rows']
                and int(torch.isneginf(after).sum())==arithmetic['negative']
                and cols[:8].tolist()==arithmetic['peak_columns'],'NONFINITE_RECEIVER_DELTA')
        facts=dict(peak_columns=cols[:8].tolist(),negative=arithmetic['negative'],
                   positive=arithmetic['positive'],skipped=len(rows)-changes)
        if not changes:
            facts['skip']='NO_OVERFLOW'
    facts.update(valid_rows=len(rows),changed=changes,original_finite=True,nontarget_exact=True)
    if sample:
        facts.update(rows=len(original),valid=list(rows),width=original.shape[1],
                     before=_hash(before),after=_hash(after),original=_hash(original),received=_hash(observed))
    return facts
