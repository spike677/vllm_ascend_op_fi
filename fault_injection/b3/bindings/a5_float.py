"""Float codecs at the A5 operand boundary. A byte view is never an INT8 operand."""
import torch

from .interfaces import check


def raw(x):
    value=x.detach().contiguous()
    if value.element_size()!=1 and (not value.ndim or value.stride(-1)!=1):
        value=value.reshape(-1).clone(memory_format=torch.contiguous_format).reshape(value.shape or (1,))
    return value.view(torch.uint8)


def finite(x):
    check(bool(torch.isfinite(x).all()),'A5_NONFINITE')
    return x


def decode(q, fp4=False):
    if fp4:
        check(str(q.dtype) in ('torch.uint8','torch.float4_e2m1fn_x2'), 'FP4_ENCODING')
        b=raw(q)
        n=torch.stack((b & 15,b >> 4),-1).flatten(-2)
        values=torch.tensor((0.,.5,1.,1.5,2.,3.,4.,6.),device=q.device,dtype=torch.float32)
        magnitude=values[(n & 7).long()]
        return torch.where(n>=8,-magnitude,magnitude)
    check(q.dtype in (torch.uint8,torch.float8_e4m3fn),'FP8_ENCODING')
    return finite(raw(q).view(torch.float8_e4m3fn).float())


def encode(x, fp4=False, floor=False):
    """E2M1FN packs even logical columns in the low nibble. Ties go to even."""
    x=finite(x.float())
    if fp4:
        check(x.size(-1)%2==0,'FP4_PAIR')
        a=x.abs().clamp(max=6.)
        ordinal=torch.zeros_like(x,dtype=torch.uint8)
        levels=(0.,.5,1.,1.5,2.,3.,4.,6.)
        for i,(lo,hi) in enumerate(zip(levels,levels[1:])):
            mid=(lo+hi)/2
            higher=(torch.where(x<0,a>lo,a>=hi) if floor else (a>=mid if i%2 else a>mid))
            ordinal=ordinal+higher.to(torch.uint8)
        ordinal=ordinal | (torch.signbit(x).to(torch.uint8)<<3)
        return ordinal[...,::2] | (ordinal[...,1::2]<<4)
    x=x.clamp(-448.,448.)
    q=x.to(torch.float8_e4m3fn)
    if not floor:
        return q
    # For a rounded-up finite E4M3 code use the adjacent lower floating point
    # number, including the transition from negative zero to the first subnormal.
    b=raw(q).to(torch.int32)
    previous=torch.where(b>=128,b+1,b-1)
    return torch.where(q.float()>x,previous,b).byte().view(q.dtype)


def scales(s):
    if str(s.dtype) in ('torch.uint8','torch.float8_e8m0fnu'):
        e=raw(s)
        check(not bool((e==255).any()),'MX_SCALE_NAN')
        v=torch.exp2(e.float()-127)
    else:
        check(s.dtype in (torch.bfloat16,torch.float32),'A5_SCALE_ENCODING')
        v=s.float()
    check(bool((finite(v)>0).all()),'A5_SCALE')
    return v


def store_scale(v,s):
    check(bool((finite(v)>0).all()),'A5_SCALE')
    if str(s.dtype) in ('torch.uint8','torch.float8_e8m0fnu'):
        out=(torch.log2(v).round()+127).clamp(0,254).byte().view(s.dtype)
    else:
        out=v.to(s.dtype)
    scales(out)
    return out


def layout(s,rows,k,block):
    count=(k+block-1)//block
    if block==32 and s.dtype!=torch.float32:
        check(str(s.dtype) in ('torch.uint8','torch.float8_e8m0fnu') and
              tuple(s.shape) in ((rows,(count+1)//2,2),(rows,count)), 'MX_LAYOUT')
    else:
        check(s.dtype==torch.float32 and s.numel()==rows*count and s.shape[0]==rows,
              'FP8_SCALE_LAYOUT')
    return count


def activation(q,s,x,spans,spec,*,fp4=False,block=None,previous=None):
    from ..quant_squeeze import validate_spans
    check(x.ndim==2 and x.dtype in (torch.float16,torch.bfloat16,torch.float32)
          and q.device==s.device==x.device and q.ndim==2 and len(q)==len(x)
          and x.size(1)==q.size(1)*(2 if fp4 else 1),'A5_LOGICAL_SHAPE')
    validate_spans(spans,len(x))
    n=spans[-1].stop
    check(spans[0].start==0 and all(a.stop==b.start for a,b in zip(spans,spans[1:])),
          'A5_PADDING')
    block=block or x.size(1)
    count=layout(s,len(x),x.size(1),block)
    mode=spec.mode
    v=scales(s[:n]).reshape(n,-1)[:,:count]
    decode(q[:n],fp4)
    data=raw(q).clone()
    target=s.clone()
    scale=target.reshape(len(x),-1)
    check(scale.data_ptr()==target.data_ptr(),'A5_SCALE_VIEW')
    gain=spec.gain
    if mode=='previous':
        for r in spans:
            if r.stop-r.start>1:
                data[r.stop-1].copy_(raw(q[r.stop-2]))
    elif mode=='previous_scale':
        check(previous is not None and previous.shape==v.shape,'A5_PREVIOUS_SCALE')
        scale[:n,:count].copy_(store_scale(previous,s))
    elif mode in ('saturation','shared_int8','requant_scale','transfer','requant','floor_fixed'):
        if mode=='shared_int8':
            if len(spans)<2:
                return q,s,0
            v=v.amax(dim=0,keepdim=True).expand_as(v)
        elif mode in ('saturation','requant_scale','transfer'):
            v=v*gain
        saved=store_scale(v,s)
        scale[:n,:count].copy_(saved)
        if mode!='transfer':
            physical=scales(saved).repeat_interleave(block,dim=1)[:,:x.size(1)]
            values=finite(x[:n].float())/physical
            if mode=='requant':
                values=values*gain
            coded=raw(encode(values,fp4))
            if mode=='floor_fixed':
                down=raw(encode(values,fp4,True))
                original=data[:n]
                mask=torch.where(original==coded,255,0).byte()
                if fp4:
                    mask=torch.where(((original^coded)&15)==0,15,0).byte() | torch.where(
                        ((original^coded)&240)==0,240,0).byte()
                coded=(down&mask)|(original&~mask)
            data[:n].copy_(coded)
    else:
        raise ValueError('A5_MODE')
    changed=int((data!=raw(q)).sum())+int((raw(target)!=raw(s)).sum())
    return data.view(q.dtype),target,changed
