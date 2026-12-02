"""A.precision arithmetic for actual operands; no global dtype/round patches."""
import torch


def cast_roundtrip(value, dtype):
    if not value.is_floating_point() or dtype not in (torch.float16,torch.bfloat16,torch.float32):
        raise ValueError('PRECISION_FLOAT_DTYPE_REQUIRED')
    return value.to(dtype).to(value.dtype)


def symmetric_precision(value, bits):
    if type(bits) is not int or bits not in (2,4,8) or not value.is_floating_point():
        raise ValueError('PRECISION_REVIEWED_BITS_REQUIRED')
    if not torch.isfinite(value).all().item():raise ValueError('PRECISION_FINITE_INPUT_REQUIRED')
    maximum=value.float().abs().max()
    if maximum.item()==0:return value.clone()
    bound=2**(bits-1)-1;scale=maximum/bound
    return (torch.round(value.float()/scale).clamp(-bound,bound)*scale).to(value.dtype)


def conv_operands(values, *, variant, bits=None):
    """Preserve all original geometry; bias is converted only for dtype mode."""
    if variant not in ('compute_fp16','precision_bits','input_e4m3range'):raise ValueError('CONV_PRECISION_VARIANT_UNKNOWN')
    x,w,b=values['input'],values['weight'],values['bias']
    if (x.dtype!=w.dtype or not x.is_floating_point() or x.device!=w.device
            or x.ndim not in (4,5) or w.ndim!=x.ndim
            or (b is not None and (b.dtype!=x.dtype or b.device!=x.device))):
        raise ValueError('CONV_PRECISION_OPERAND_LAYOUT_REQUIRED')
    result=dict(values)
    if variant=='compute_fp16':
        result.update(input=x.to(torch.float16),weight=w.to(torch.float16),bias=None if b is None else b.to(torch.float16))
    elif variant=='input_e4m3range':
        from .approved_quant_variants import conv3d_input_e4m3range_fakequant
        result['input']=conv3d_input_e4m3range_fakequant(x)
    else:
        result.update(input=symmetric_precision(x,bits),weight=symmetric_precision(w,bits))
    return result
