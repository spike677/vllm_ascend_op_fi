"""Acceptance-only fixed-stack reference, independent of replacement kernels.

The reference starts from producer inputs on the admitted device. It never
reads a replacement and never grants a tolerance or normalizes output bytes.
CPU versus NPU stage differences remain separately recorded diagnostics.
"""
import torch


def key_reference(value,*,granularity,format,pre_rope=None):
    if granularity not in ('token','head') or format not in ('integer','floating'):
        raise ValueError('REFERENCE_FORMAT')
    producer=value.detach().clone();scale_input=producer if pre_rope is None else pre_rope.detach().clone()
    if producer.ndim!=3 or scale_input.shape!=producer.shape or scale_input.dtype!=producer.dtype or scale_input.device!=producer.device:
        raise ValueError('REFERENCE_PRODUCER_LAYOUT')
    bound={'integer':7,'floating':448}[format]
    axes=(-2,-1) if granularity=='token' else (-1,)
    factor=torch.div(torch.div(torch.amax(torch.abs(scale_input.float()),dim=axes,keepdim=True),bound),16)
    denominator=torch.where(factor.eq(0),torch.ones_like(factor),factor)
    lattice_input=torch.clamp(torch.div(producer.float(),denominator),-bound,bound)
    if format=='integer':code=torch.round(lattice_input)
    else:
        magnitude=torch.abs(lattice_input)
        exponent=torch.floor(torch.log2(torch.clamp_min(magnitude,2.**-6)))
        quantum=torch.pow(2.,torch.sub(exponent,3))
        nearest=torch.clamp_max(torch.mul(torch.round(torch.div(magnitude,quantum)),quantum),448)
        coarse_exp=torch.floor(torch.log2(torch.clamp_min(nearest,2.**-6)))
        coarse_quantum=torch.pow(2.,torch.sub(coarse_exp,1))
        code=torch.mul(torch.mul(torch.sign(lattice_input),torch.floor(torch.div(nearest,coarse_quantum))),coarse_quantum)
    result=torch.mul(code,factor).to(producer.dtype)
    valid=torch.isfinite(producer).all() & torch.isfinite(scale_input).all()
    return torch.where(valid,result,producer)


def activation_reference(value,scale,mode):
    producer=value.detach().clone();old_scale=scale.detach().clone()
    if producer.ndim!=2 or old_scale.numel()!=producer.shape[0]:raise ValueError('REFERENCE_TOKEN_SCALE_LAYOUT')
    factors=old_scale.float().reshape(-1,1)
    if mode=='saturation':factors=torch.div(factors,256)
    elif mode=='floor':factors=torch.mul(factors,64)
    elif mode=='batch':factors=torch.div(torch.amax(torch.abs(producer.float())).expand(producer.shape[0],1),7)
    elif mode!='requant':raise ValueError('REFERENCE_MODE')
    divisor=torch.where(factors.eq(0),torch.ones_like(factors),factors)
    numerator=torch.mul(producer.float(),256) if mode=='requant' else producer.float()
    normalized=torch.div(numerator,divisor)
    discrete=torch.floor(normalized) if mode=='floor' else torch.round(normalized)
    lo,hi=(-7,7) if mode=='batch' else (-128,127)
    return torch.clamp(discrete,lo,hi).to(torch.int8),factors.reshape(old_scale.shape).to(old_scale.dtype)


def output_requant_reference(value,scale):
    producer=value.detach().clone();factor=torch.div(scale.detach().clone().float().reshape(-1,1),256)
    if producer.ndim!=2 or factor.shape[0]!=producer.shape[0]:raise ValueError('REFERENCE_OUTPUT_SCALE_LAYOUT')
    divisor=torch.where(factor.eq(0),torch.ones_like(factor),factor)
    code=torch.clamp(torch.round(torch.div(producer.float(),divisor)),-128,127)
    return torch.mul(code,factor).to(producer.dtype)


def precision_reference(value):
    producer=value.detach().clone()
    factor=torch.div(torch.amax(torch.abs(producer.float())),7)
    divisor=torch.where(factor.eq(0),torch.ones_like(factor),factor)
    code=torch.clamp(torch.round(torch.div(producer.float(),divisor)),-7,7)
    result=torch.mul(code,factor)
    if producer.dtype==torch.int8:result=torch.clamp(torch.round(result),-128,127)
    return result.to(producer.dtype)
