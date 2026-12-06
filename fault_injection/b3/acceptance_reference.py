"""Acceptance-only fixed-stack reference, independent of replacement kernels.

The reference starts from producer inputs on the admitted device. It never
reads a replacement and never grants a tolerance or normalizes output bytes.
CPU versus NPU stage differences remain separately recorded diagnostics.
"""
import torch


def key_reference(value,*,granularity,format,pre_rope=None,evidence=False):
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
        log=torch.log2(torch.clamp_min(magnitude,2.**-6));exponent=torch.floor(log)
        quantum=torch.pow(2.,torch.sub(exponent,3))
        ratio=torch.div(magnitude,quantum);nearest_code=torch.round(ratio)
        nearest=torch.clamp_max(torch.mul(nearest_code,quantum),448)
        coarse_log=torch.log2(torch.clamp_min(nearest,2.**-6));coarse_exp=torch.floor(coarse_log)
        coarse_quantum=torch.pow(2.,torch.sub(coarse_exp,1))
        coarse_ratio=torch.div(nearest,coarse_quantum);coarse_code=torch.floor(coarse_ratio)
        code=torch.mul(torch.mul(torch.sign(lattice_input),coarse_code),coarse_quantum)
    result=torch.mul(code,factor).to(producer.dtype)
    valid=torch.isfinite(producer).all() & torch.isfinite(scale_input).all()
    result=torch.where(valid,result,producer)
    if evidence:
        from .acceptance_semantics import ReferenceValue,uniform,fp8,dequantized
        ideal_scale=scale_input.detach().cpu().double().abs().amax(dim=axes,keepdim=True)/bound/16
        report=(uniform(producer,ideal_scale,factor,lattice_input,code,lo=-7,hi=7) if format=='integer' else
                fp8(producer,ideal_scale,factor,lattice_input,nearest,code,stages=dict(log=log,exponent=exponent,quantum=quantum,ratio=ratio,nearest_code=nearest_code,
                    coarse_log=coarse_log,coarse_exponent=coarse_exp,coarse_quantum=coarse_quantum,coarse_ratio=coarse_ratio,coarse_code=coarse_code)))
        return ReferenceValue(result,dequantized(report,code,factor,result))
    return result


def activation_reference(value,scale,mode,*,evidence=False):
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
    q=torch.clamp(discrete,lo,hi).to(torch.int8);s=factors.reshape(old_scale.shape).to(old_scale.dtype)
    if evidence:
        from .acceptance_semantics import ReferenceValue,uniform
        x=producer.detach().cpu().double();ideal=old_scale.detach().cpu().double().reshape(-1,1)
        if mode=='saturation':ideal=ideal/256
        elif mode=='floor':ideal=ideal*64
        elif mode=='batch':ideal=x.abs().amax().expand(x.shape[0],1)/7
        if mode=='requant':x=x*256
        report=uniform(x,ideal,factors,normalized,q,lo=lo,hi=hi,rounding='floor' if mode=='floor' else 'nearest')
        return ReferenceValue(q,report),ReferenceValue(s,report)
    return q,s


def output_requant_reference(value,scale,*,evidence=False):
    producer=value.detach().clone();factor=torch.div(scale.detach().clone().float().reshape(-1,1),256)
    if producer.ndim!=2 or factor.shape[0]!=producer.shape[0]:raise ValueError('REFERENCE_OUTPUT_SCALE_LAYOUT')
    divisor=torch.where(factor.eq(0),torch.ones_like(factor),factor)
    normalized=torch.div(producer.float(),divisor)
    code=torch.clamp(torch.round(normalized),-128,127)
    result=torch.mul(code,factor).to(producer.dtype)
    if evidence:
        from .acceptance_semantics import ReferenceValue,uniform,dequantized
        report=uniform(producer,scale.detach().cpu().double().reshape(-1,1)/256,factor,normalized,code,lo=-128,hi=127)
        return ReferenceValue(result,dequantized(report,code,factor,result))
    return result


def precision_reference(value,*,evidence=False):
    producer=value.detach().clone()
    factor=torch.div(torch.amax(torch.abs(producer.float())),7)
    divisor=torch.where(factor.eq(0),torch.ones_like(factor),factor)
    normalized=torch.div(producer.float(),divisor)
    code=torch.clamp(torch.round(normalized),-7,7)
    result=torch.mul(code,factor)
    if producer.dtype==torch.int8:result=torch.clamp(torch.round(result),-128,127)
    result=result.to(producer.dtype)
    if evidence:
        from .acceptance_semantics import ReferenceValue,precision,dequantized
        report=precision(producer,factor,normalized,code)
        # The scalar stage broadcasts, but copy large matrix stages in chunks.
        for start in range(0,result.numel(),1024*1024):
            report=dequantized(report,code.reshape(-1)[start:start+1024*1024],factor,result.reshape(-1)[start:start+1024*1024])
        return ReferenceValue(result,report)
    return result


def visual_ternary_reference(value,*,evidence=False):
    producer=value.detach().clone()
    factor=torch.div(torch.amax(torch.abs(producer.float())),16)
    divisor=torch.where(factor.eq(0),torch.ones_like(factor),factor)
    normalized=torch.div(producer.float(),divisor)
    code=torch.clamp(torch.round(normalized),-1,1)
    result=torch.mul(code,factor).to(producer.dtype)
    if evidence:
        from .acceptance_semantics import ReferenceValue,uniform,dequantized
        ideal=producer.detach().cpu().double().abs().amax()/16
        report=uniform(producer,ideal,factor,normalized,code,lo=-1,hi=1)
        return ReferenceValue(result,dequantized(report,code,factor,result))
    return result


def communication_reference(value,*,evidence=False):
    producer=value.detach().clone()
    factor=torch.amax(torch.abs(producer.float()))
    normalized=torch.div(producer.float(),torch.where(factor.eq(0),torch.ones_like(factor),factor))
    code=torch.clamp(torch.round(normalized),-1,1)
    result=torch.mul(code,factor).to(producer.dtype)
    if evidence:
        from .acceptance_semantics import ReferenceValue,uniform,dequantized
        ideal=producer.detach().cpu().double().abs().amax()
        report=uniform(producer,ideal,factor,normalized,code,lo=-1,hi=1)
        return ReferenceValue(result,dequantized(report,code,factor,result))
    return result
