"""Quantization of observed post-RoPE K and exact owned-slot interval planning."""
import torch

class QuantizationBoundError(ValueError):
    def __init__(self,metrics):
        self.metrics=metrics
        super().__init__('ROW14_ERROR_EXCEEDS_QUANTIZATION_STEP')

def slot_intervals(slots,block_size,cache_blocks,owned_pages):
    if type(block_size) is not int or block_size<1 or not slots or len(set(slots))!=len(slots):raise ValueError('KV_SLOT_MAPPING_INVALID')
    result=[]
    for slot in sorted(slots):
        if type(slot) is not int or slot<0 or slot>=block_size*cache_blocks or slot//block_size not in owned_pages:raise ValueError('KV_SLOT_OUTSIDE_REQUEST')
        page,offset=divmod(slot,block_size)
        if result and result[-1][0]==page and result[-1][2]==offset:result[-1]=(page,result[-1][1],offset+1)
        else:result.append((page,offset,offset+1))
    return result


def quantize_key(key,*,format='int8',granularity='per_token',scale_source='post_rope',pre_rope=None,allow_saturation=False):
    if format not in ('int8','fp8_e4m3') or granularity not in ('per_token','per_head') or scale_source not in ('post_rope','pre_rope'):raise ValueError('ROW14_UNKNOWN_MODE')
    if not torch.is_tensor(key) or key.ndim!=3 or key.dtype not in (torch.float16,torch.bfloat16,torch.float32) or not key.numel():raise ValueError('ROW14_KEY_LAYOUT')
    if scale_source=='pre_rope' and (not torch.is_tensor(pre_rope) or pre_rope.shape!=key.shape or pre_rope.device!=key.device or pre_rope.dtype!=key.dtype):raise ValueError('ROW14_PRE_ROPE_SOURCE_UNPROVEN')
    if type(allow_saturation) is not bool or (allow_saturation and scale_source!='pre_rope'):raise ValueError('ROW14_SATURATION_POLICY_UNREVIEWED')
    source=(key if scale_source=='post_rope' else pre_rope).detach().float().cpu()
    value=key.detach().float().cpu()
    if not bool(torch.isfinite(value).all() and torch.isfinite(source).all()):raise ValueError('ROW14_NONFINITE_KEY')
    dims=(-2,-1) if granularity=='per_token' else (-1,)
    maximum=source.abs().amax(dim=dims,keepdim=True)
    scale=maximum/(127 if format=='int8' else 448)
    safe=torch.where(scale==0,torch.ones_like(scale),scale)
    if bool(((scale==0).expand_as(value)&(value!=0)).any()):raise ValueError('ROW14_ZERO_SOURCE_SCALE_NONZERO_VALUE')
    if format=='int8':
        rounded=torch.round(value/safe);saturated=(rounded < -128)|(rounded>127)
        encoded=rounded.clamp(-128,127);decoded=encoded*safe
        bound=safe.expand_as(value)
    else:
        saturated=(value/safe).abs()>448
        normalized=(value/safe).clamp(-448,448)
        encoded=normalized.to(torch.float8_e4m3fn);q=encoded.float();decoded=q*safe
        # Full spacing of the E4M3 lattice at the quantized magnitude, including
        # subnormals; this is a per-element step, not one global FP8 epsilon.
        exponent=torch.floor(torch.log2(q.abs().clamp_min(2.0**-6)))
        bound=torch.pow(2.0,exponent-3)*safe
    result=decoded.to(key.dtype).to(key.device)
    error=(result.detach().float().cpu()-value).abs()
    changed=int((result!=key).sum().item())
    violations=error>bound+torch.finfo(torch.float32).eps*maximum.expand_as(value)
    if bool(violations.any()) and not (allow_saturation and not bool((violations & ~saturated).any())):
        index=tuple(int(i) for i in violations.nonzero()[0])
        raise QuantizationBoundError(dict(format=format,granularity=granularity,scale_source=scale_source,
            violations=int(violations.sum()),index=list(index),original_value=float(value[index]),
            quantized_value=float(result.detach().float().cpu()[index]),element_error=float(error[index]),
            element_step=float(bound.expand_as(value)[index]),source_absmax=float(maximum.expand_as(value)[index])))
    return result,dict(format=format,granularity=granularity,scale_source=scale_source,changed_elements=changed,
                      max_abs_error=float(error.max()),mse=float(error.square().mean()),max_step=float(bound.max()),
                      error_within_element_step=not bool(violations.any()),step_bound_violations=int(violations.sum()),
                      saturated_elements=int(saturated.sum()),saturation_allowed=allow_saturation,
                      non_saturation_error_within_step=not bool((violations & ~saturated).any()),host_torch_reference=True)
