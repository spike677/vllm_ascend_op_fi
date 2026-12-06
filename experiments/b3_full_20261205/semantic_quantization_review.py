"""CPU float64 semantic check; cannot satisfy the separate byte-write gate."""
import torch


def fp32_ulp(value):
    rounded=value.to(torch.float32)
    above=torch.nextafter(rounded,torch.full_like(rounded,float('inf'))).double()
    below=torch.nextafter(rounded,torch.full_like(rounded,float('-inf'))).double()
    return torch.maximum((above-rounded.double()).abs(),(rounded.double()-below).abs())


def review(producer,*,ideal_scale,device_scale,device_normalized,device_code,lo,hi,rounding='nearest'):
    """Arguments are original inputs/stages, never inferred from output bytes.

    Scope: FP32 scale/division followed by one uniform integer quantizer. The
    FP8 log2/pow chain and BF16 matmul reduction require separate stage reviews.
    """
    if rounding not in ('nearest','floor') or type(lo) is not int or type(hi) is not int or lo>=hi:
        raise ValueError('SEMANTIC_QUANTIZER_SCOPE')
    values=[x.detach().cpu().double() for x in (producer,ideal_scale,device_scale,device_normalized,device_code)]
    x,scale,actual_scale,normalized,code=values
    if not all(bool(torch.isfinite(v).all()) for v in values):raise ValueError('SEMANTIC_FINITE_SCOPE')
    if bool((scale<0).any()) or bool((actual_scale<0).any()):raise ValueError('SEMANTIC_SCALE_SIGN')
    if not bool(((actual_scale-scale).abs()<=2*fp32_ulp(scale)).all()):raise ValueError('SEMANTIC_SCALE_2_ULP')
    ideal=x/torch.where(scale==0,torch.ones_like(scale),scale)
    ideal=ideal.clamp(lo,hi);normalized=normalized.clamp(lo,hi)
    # Four FP32 ULPs cover the admitted scale/division chain, not a free atol.
    bound=4*fp32_ulp(ideal)
    if not bool(((normalized-ideal).abs()<=bound).all()):raise ValueError('SEMANTIC_NORMALIZED_4_ULP')
    expected=(ideal.round() if rounding=='nearest' else ideal.floor()).clamp(lo,hi)
    actual=(normalized.round() if rounding=='nearest' else normalized.floor()).clamp(lo,hi)
    if not torch.equal(code,actual):raise ValueError('SEMANTIC_DEVICE_CODE')
    difference=(code-expected).abs()
    if not bool((difference<=1).all()):raise ValueError('SEMANTIC_MORE_THAN_ONE_LEVEL')
    changed=difference!=0
    distance=(ideal-(ideal.floor()+.5)).abs() if rounding=='nearest' else (ideal-ideal.round()).abs()
    if not bool((~changed | (distance<=bound)).all()):raise ValueError('SEMANTIC_NOT_AT_ROUNDING_BOUNDARY')
    return dict(status='SEMANTIC_SCOPE_PASSED',dtype='CPU_float64',rounding=rounding,
                scale_ulp_limit=2,normalized_ulp_limit=4,quantization_level_limit=1,
                boundary_differences=int(changed.sum()),elements=x.numel(),byte_gate_satisfied=False)
