"""Physical encodings of routed projections. No model selection or write.

A storage word, a logical quantized code and a floating point scale have
different semantics. Adapters must supply the verified layout and grouping.
"""
import torch

from .primitives import offset_signed_codes, expand_peak
from .service_projection import require


def packed_i4_offset(raw, *, gain, lanes=None):
    """Host reference for *explicit* signed low/high INT4 lanes of packed bytes.

    No implicit conversion of an INT8 gain. No requantization claim.
    """
    require(isinstance(raw,torch.Tensor) and raw.device.type=='cpu'
            and raw.dtype==torch.uint8 and raw.numel()>0 and raw.is_contiguous(),
            'EXPERT_PACKED_BYTES')
    if lanes is not None:
        require(isinstance(lanes,torch.Tensor) and lanes.device.type=='cpu'
                and lanes.dtype==torch.bool and lanes.shape==(*raw.shape,2),'EXPERT_LANES')
    result=torch.zeros_like(raw)
    for i in range(2):
        nibble=(raw>>(4*i))&15
        signed=(nibble^8).to(torch.int8)-8
        shifted=offset_signed_codes(signed,gain=gain,bits=4)
        if lanes is not None:
            shifted=torch.where(lanes[...,i],shifted,signed)
        result |= (shifted.to(torch.uint8)&15)<<(4*i)
    return result


def scale_floats(words):
    """ModelSlim per-channel positive FP32, zero-extended to INT64."""
    require(isinstance(words,torch.Tensor) and words.device.type=='cpu' and
            words.dtype==torch.int64 and words.numel()>0 and words.is_contiguous()
            and not torch.any((words<=0)|(words>0x7fffffff)).item(),'EXPERT_SCALE_WORDS')
    values=words.to(torch.int32).view(torch.float32)
    require(torch.isfinite(values).all().item() and (values>0).all().item()
            and torch.equal(values.view(torch.int32).to(torch.int64),words),'EXPERT_SCALE_ROUNDTRIP')
    return values


def scale_words(values):
    require(isinstance(values,torch.Tensor) and values.device.type=='cpu' and
            values.dtype==torch.float32 and values.numel() and values.is_contiguous()
            and torch.isfinite(values).all().item() and (values>0).all().item(),
            'EXPERT_SCALE_TARGET')
    out=values.view(torch.int32).to(torch.int64)
    require(torch.equal(scale_floats(out),values),'EXPERT_SCALE_ENCODE')
    return out


def channel_groups(scale, *, gate_up):
    """The producer domain is one projection of a single expert."""
    require(isinstance(scale,torch.Tensor) and scale.device.type=='cpu'
            and scale.is_contiguous() and scale.ndim>=2 and scale.numel()>0
            and type(gate_up) is bool and scale.dtype in (torch.float32,torch.bfloat16)
            and (torch.isfinite(scale)&(scale>0)).all().item(),'EXPERT_SCALES')
    if gate_up:
        require(scale.ndim==2 and scale.shape[1]%2==0,'EXPERT_GATE_UP')
    else:
        require(scale.ndim==2 or scale.ndim==3 and scale.shape[1]==1,'EXPERT_DOWN')
    return scale.view(len(scale),2 if gate_up else 1,-1)


def peak_target(scale, peak, *, gate_up, gain):
    """Use a controller-verified per-expert peak, across the relevant shards."""
    groups=channel_groups(scale,gate_up=gate_up)
    require(type(gain) in (float,int) and gain>1 and isinstance(peak,torch.Tensor)
            and peak.dtype==torch.float32 and peak.device.type=='cpu'
            and peak.shape==groups.shape[:2] and (peak>=groups.amax(-1).float()).all().item(),
            'EXPERT_DOMAIN')
    rounded=expand_peak(peak,gain=gain,dtype=scale.dtype)
    require((torch.isfinite(rounded)&(rounded>groups.amax(-1))).all().item(),'EXPERT_RANGE')
    return rounded.unsqueeze(-1).expand_as(groups).contiguous().view_as(scale)
