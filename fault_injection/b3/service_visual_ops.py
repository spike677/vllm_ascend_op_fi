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
    low = x.detach().float().cpu().to(torch.float8_e4m3fn).float()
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


def patch_operands(x, weight, bias, *, mode, strength, spans):
    """Operate on unsharded live patches. Geometry and real readers belong to adapters.

    E4M3FN input casting and same-image substitution also apply to a flattened
    Linear projection. Spatial and FP16 Conv3d variants require that operator.
    Never publish altered weights to the layer or retain input views between calls.
    """
    _require(type(strength) is int and type(spans) in (tuple, list), 'PARAMETERS')
    if isinstance(x,torch.Tensor) and x.ndim==3:
        _require(x.shape[0]==1 and weight.ndim==2,'BATCH')
        op=patch_operands(x[0],weight,bias,mode=mode,strength=strength,spans=spans)
        return op._replace(inputs=op.inputs.unsqueeze(0))
    values=(x,weight) if bias is None else (x,weight,bias)
    _require(all(isinstance(t, torch.Tensor) and t.device == x.device
                 and t.dtype == x.dtype and t.numel() and t.layout == torch.strided
                 for t in values), 'OPERANDS')
    _require(x.dtype in (torch.float16,torch.bfloat16,torch.float32) and
             x.ndim == weight.ndim and x.ndim in (2,5) and x.shape[1:] == weight.shape[1:]
             and (x.ndim==2 if bias is None else bias.shape == (len(weight),)), 'GEOMETRY')
    validate_spans(spans, len(x))
    if mode == 'image_previous':
        _require(strength == 1, 'PREVIOUS_DISTANCE')
        _finite(x[s.start:s.stop] for s in spans)
        private,pairs = previous_patches(x,spans)
        return PatchOperands(private,weight,bias,pairs)
    _require(sum(s.stop - s.start for s in spans) == len(x), 'DENSE_CONV' if x.ndim==5 else 'DENSE_LINEAR')
    _finite(values)
    if mode == 'patch_input_e4m3fn':
        _require(strength == 3, 'FRACTION_BITS')
        return PatchOperands(e4m3fn_inputs(x),weight,bias)
    _require(x.ndim == 5, 'DENSE_CONV')
    if mode == 'patch_truncate_fp16':
        # Strength is the number of FP16 fraction bits cleared, 10 for the
        # archived high-strength case. No claim about accumulator precision.
        _require(1 <= strength <= 10, 'MANTISSA_BITS')
        values = tuple(mantissa(t.to(torch.float16),10-strength) for t in (x,weight,bias))
        _finite(values)
        return PatchOperands(*values)
    if mode == 'patch_asymmetric':
        _require(tuple(x.shape[-3:]) == (2,16,16) and strength == 15, 'PADDING_GEOMETRY')
        return PatchOperands(asymmetric_patch_padding(x),weight,bias)
    raise ValueError('PATCH_UNKNOWN_VARIANT')
