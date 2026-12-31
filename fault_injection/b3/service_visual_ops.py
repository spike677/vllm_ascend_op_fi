"""Private visual operands. Binding must prove the actual image spans and operator."""
from typing import NamedTuple

import torch

from .primitives import mantissa
from .quant_squeeze import validate_spans
from .vision import asymmetric_patch_padding


class PatchOperands(NamedTuple):
    inputs: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor | None
    # One (source, destination) pair per eligible image, in physical patch order.
    pairs: tuple = ()


def _require(ok, reason):
    if not ok:
        raise ValueError('PATCH_' + reason)


def _finite(values):
    _require(all(torch.isfinite(t).all().item() for t in values), 'NONFINITE')


def e4m3fn_inputs(x):
    """The finite E4M3FN representation, distinct from uniform 448-level scaling."""
    _finite((x,))
    low = x.detach().float().clamp(-448.0, 448.0).cpu().to(torch.float8_e4m3fn).float()
    _finite((low,))
    return low.to(x)


def previous_patches(x, spans):
    """Substitute the previous patch only within the same complete image."""
    validate_spans(spans, len(x))
    pairs = tuple((p.stop - 2, p.stop - 1) for p in spans if p.stop - p.start >= 2)
    if not pairs:
        return x, pairs
    private = x.clone()
    for src, dst in pairs:
        private[dst].copy_(x[src])
    return private, pairs


def symmetric_quant(value, bits):
    """Signed narrow range with an independent per-tensor scale and no zero point."""
    _require(type(bits) is int and bits in (2,4,8), 'QUANT_BITS')
    qmax = (1 << (bits-1)) - 1
    data = value.detach().float()
    scale = data.abs().amax() / qmax
    step = torch.where(scale > 0, scale, torch.ones_like(scale))
    return ((data / step).round().clamp(-qmax,qmax) * scale).to(value.dtype)


def previous_spatial(x, weight, stride, padding, dilation, spans):
    """One adjacent spatial tile per sample. The batch axis never supplies a predecessor."""
    from .vision import spatial_geometry
    grid = spatial_geometry(x,weight.shape[2:],stride,padding,dilation)
    step = stride if stride is not None else weight.shape[2:]
    h,w = (step,step) if isinstance(step,int) else step[-2:]
    rows,cols = (a[0] for a in grid)
    height,width = min(h,x.size(-2)),min(w,x.size(-1))
    if cols > 1 and x.size(-1) > w:
        width = min(w,x.size(-1)-w)
        src = x[..., -height:, -w-width:-w]
        delta = 1
    elif rows > 1 and x.size(-2) > h:
        height = min(h,x.size(-2)-h)
        src = x[..., -h-height:-h, -width:]
        delta = cols
    else:
        return x,()
    private = x.clone()
    for span in spans:
        private[span.start:span.stop,...,-height:,-width:].copy_(src[span.start:span.stop])
    ends = ((i+1)*rows*cols-1 for span in spans for i in range(span.start,span.stop))
    return private,tuple((end-delta,end) for end in ends)


def patch_operands(x, weight, bias, *, mode, strength, spans,
                   stride=None, padding=0, dilation=1, groups=1):
    """Construct private operands at the actual projection. Never write module storage."""
    _require(type(strength) is int and type(spans) in (tuple,list), 'PARAMETERS')
    values = (x,weight) if bias is None else (x,weight,bias)
    _require(all(isinstance(t,torch.Tensor) and t.device == x.device
                 and t.dtype == x.dtype and t.numel() and t.layout == torch.strided
                 for t in values), 'OPERANDS')
    linear = weight.ndim == 2
    if x.ndim == 3:
        _require(len(x)==1 and linear,'BATCH')
        op=patch_operands(x[0],weight,bias,mode=mode,strength=strength,spans=spans)
        return op._replace(inputs=op.inputs.unsqueeze(0))
    _require(x.dtype in (torch.float16,torch.bfloat16,torch.float32) and
             x.ndim == weight.ndim and x.ndim in (2,4,5) and
             groups > 0 and x.shape[1] == weight.shape[1]*groups and
             (bias is None or bias.shape == (len(weight),)), 'GEOMETRY')
    validate_spans(spans, len(x))
    if mode == 'image_previous':
        _require(strength == 1, 'PREVIOUS_DISTANCE')
        _finite(x[s.start:s.stop] for s in spans)
        if x.ndim == 4:
            private,pairs = previous_spatial(x,weight,stride,padding,dilation,spans)
        else:
            private,pairs = previous_patches(x,spans)
        return PatchOperands(private,weight,bias,pairs)
    _require(sum(s.stop-s.start for s in spans) == len(x), 'DENSE_LINEAR' if linear else 'DENSE_CONV')
    if mode == 'patch_input_e4m3fn':
        _require(strength == 3, 'FRACTION_BITS')
        _finite(values[1:])
        return PatchOperands(e4m3fn_inputs(x),weight,bias)
    _finite(values)
    if mode == 'patch_truncate_fp16':
        _require(1 <= strength <= 10, 'MANTISSA_BITS')
        actual = tuple(mantissa(t.to(torch.float16),10-strength) for t in values)
    elif mode == 'operand_quant':
        actual = tuple(symmetric_quant(t,strength) for t in values)
    elif mode == 'patch_asymmetric':
        y = asymmetric_patch_padding(x,weight.shape[2:],stride=stride,padding=padding,
                                     dilation=dilation,strength=strength)
        return PatchOperands(y,weight,bias)
    else:
        raise ValueError('PATCH_UNKNOWN_VARIANT')
    _finite(actual)
    return PatchOperands(*actual) if bias is not None else PatchOperands(*actual,None)
