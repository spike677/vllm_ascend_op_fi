"""Private operands for the text normalization and rotary service paths."""
import torch

from .primitives import norm_output
from .service_catalogue import Contract, NORM, ROTARY, TEXT_MODES
from .quant_squeeze import validate_spans


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _contract(spec, role):
    if isinstance(spec, str):
        spec = TEXT_MODES.get(spec)
    require(isinstance(spec,Contract) and spec.role==role and spec.mode in TEXT_MODES
            and TEXT_MODES[spec.mode].role==role, 'POSITION_MODE' if role==ROTARY else 'NORM_MODE')
    return spec


def offset_rows(p, limit, stride, bits):
    """Model a signed byte multiply and rebase a negative result into the legal half-window."""
    require(bits==16 and type(stride) is int and 0<stride<=1<<(bits-1), 'POSITION_STRIDE')
    sign=1<<(bits-1)
    # Keep the multiply wide until the exact narrowing point. No large table
    # or pointer is created. Only the original checked position can index a table.
    byte=p.long()*stride
    signed=(byte+sign).remainder(sign*2)-sign
    rebased=torch.where(signed<0,signed+sign,signed)
    return (rebased//stride).clamp(0,limit-1).to(p.dtype)


def logical_rows(positions, spans, limit, mode, *, stride=None):
    """Return the row to read for each valid text position. Never index by batch offset."""
    require(positions.ndim in (1, 2) and positions.dtype in (torch.int32,torch.int64)
            and (positions.ndim==1 or positions.shape[0]==3),'POSITION_LAYOUT')
    validate_spans(spans,positions.shape[-1])
    rule=_contract(mode,ROTARY)
    require(type(limit) is int and limit>0,'POSITION_CAPACITY')
    mapped=positions.clone()
    for part in spans:
        sl=slice(part.start,part.stop)
        current=positions[...,sl]
        p=current if positions.ndim==1 else current[0]
        linear=p.numel()==1 or bool(((p[1:]-p[:-1])==1).all())
        if positions.ndim==2 and (not linear or not torch.equal(current,p.expand_as(current))):
            # An image span carries temporal, height and width coordinates.
            # Leave this request alone, independent text peers remain eligible.
            continue
        require(linear and bool(((p>=0)&(p<limit)).all()),'POSITION_NOT_LINEAR_TEXT')
        if rule.mode=='offset_wraparound':
            donor=offset_rows(p,limit,stride,rule.gain)
        elif rule.mode=='position_clip':
            donor=p.clamp_max(rule.gain-1)
        elif rule.mode=='wrong_row_4096':
            donor=torch.where(p>=rule.gain,p-rule.gain,p)
        else:
            donor=(p-rule.gain).clamp_min(0)
        mapped[...,sl]=donor.expand_as(current)
    return mapped


def rotary_operand(prepared, cache, positions, spans, mode):
    """Prepare only selected rows, leaving buffers shared across layers byte-identical."""
    require(cache.ndim==2 and cache.shape[1]>0 and cache.shape[1]%2==0 and
            prepared.shape==(*positions.shape,cache.shape[1]) and
            prepared.device==positions.device==cache.device and prepared.dtype==torch.bfloat16 and
            cache.dtype in (torch.float32,torch.bfloat16),'POSITION_TABLE')
    donors=logical_rows(positions,spans,cache.shape[0],mode,stride=cache.stride(0)*cache.element_size())
    mapped=prepared.clone()
    for s in spans:
        sl=slice(s.start,s.stop)
        if positions.ndim==2 and torch.equal(positions[...,sl],donors[...,sl]):
            continue
        correct=cache[positions[...,sl].long()].to(prepared.dtype)
        require(torch.equal(prepared[...,sl,:],correct),'POSITION_SOURCE')
        mapped[...,sl,:]=cache[donors[...,sl].long()].to(prepared.dtype)
    return mapped,donors


def split_reduce(source, gamma, epsilon, offset, block):
    """Keep the BF16 materialization points of a split RMS norm explicit."""
    require(block==63 and source.numel()>0, 'NORM_SPLIT_SIZE')
    # Split only between complete token/head rows, never inside a reduction.
    rows=max(1,(1<<20)//source[0].numel())
    if len(source)<=rows:
        return _split_rows(source,gamma,epsilon,offset,block)
    out=torch.empty_like(source)
    for start in range(0,len(source),rows):
        subset=slice(start,start+rows)
        out[subset]=_split_rows(source[subset],gamma,epsilon,offset,block)
    return out


def _split_rows(source,gamma,epsilon,offset,block):
    width=source.shape[-1]
    squared=source.square()
    # Pad the last partial sum only. The divisor remains the true head width.
    pad=(-width)%block
    if pad:
        squared=torch.nn.functional.pad(squared,(0,pad))
    partial=squared.unflatten(-1,(-1,block)).sum(-1,dtype=torch.bfloat16)
    moment=partial.sum(-1,keepdim=True,dtype=torch.bfloat16)/width
    shifted=moment+epsilon
    inverse=torch.rsqrt(shifted)
    result=(source*inverse)*(gamma.float()+offset).bfloat16()
    require(bool((torch.isfinite(shifted).all() & torch.isfinite(result).all()).item()),
            'NORM_SPLIT_NONFINITE')
    return result


def normalized_operand(y, spans, mode, *, x=None, gamma=None, epsilon=None, weight_offset=0):
    """Account for the activation's outer token axis separately from heads and channels."""
    require(y.dtype==torch.bfloat16 and y.ndim in (2,3) and y.shape[-1]>0,'NORM_LAYOUT')
    validate_spans(spans,y.shape[0])
    rule=_contract(mode,NORM)
    if rule.mode!='norm_output':
        require(isinstance(x,torch.Tensor) and isinstance(gamma,torch.Tensor) and
                x.shape==y.shape and x.dtype==y.dtype and x.device==gamma.device==y.device and
                gamma.shape==(y.shape[-1],) and gamma.dtype in (torch.bfloat16,torch.float32) and
                type(epsilon) is float and 0<epsilon<1 and weight_offset in (0,1),'NORM_PARAMETERS')
    result=y.clone()
    for part in spans:
        sl=slice(part.start,part.stop)
        if rule.mode=='norm_output':
            result[sl]=norm_output(y[sl],gain=rule.gain)
        elif rule.mode=='split_reduce':
            result[sl]=split_reduce(x[sl],gamma,epsilon,weight_offset,rule.gain)
        else:
            source=x[sl].float()
            moment=source.square().mean(dim=-1,keepdim=True)
            result[sl]=(source*torch.rsqrt(moment*rule.gain+epsilon)*(gamma.float()+weight_offset)).to(y.dtype)
    return result
