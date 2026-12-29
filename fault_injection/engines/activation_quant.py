"""A.quant reference arithmetic; explicit local scale and rounding, no hooks.

This engine only describes quantization. An adapter must prove the real source
call and QMM consumer before it can claim any injected event.
"""
import math
import torch


def round_clip_int8(ratio,*,rounding='nearest_even',qmin=-127,qmax=127):
    """Common A.quant code conversion; callers own scale selection/validation.

    Batch keeps its compensated scalar scale and zero-input convention. Row31
    keeps its original dequantized-output scale source. Sharing conversion must
    not silently equate these different fault semantics.
    """
    if rounding not in ('nearest_even','trunc'):
        raise ValueError('ACTIVATION_QUANT_ROUNDING_UNKNOWN')
    if type(qmin) is not int or type(qmax) is not int or not -128<=qmin<qmax<=127:
        raise ValueError('ACTIVATION_QUANT_INT8_BOUNDS_REQUIRED')
    rounded=torch.round(ratio) if rounding=='nearest_even' else torch.trunc(ratio)
    return rounded.clamp(qmin,qmax).to(torch.int8).contiguous(),rounded


def quantize(x, scale, *, rounding, qmin=-127, qmax=127):
    if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim != 2:
        raise ValueError('ACTIVATION_QUANT_FLOAT_MATRIX_REQUIRED')
    if (not isinstance(scale, torch.Tensor) or scale.device != x.device
            or not scale.is_floating_point() or scale.shape not in ((x.shape[0],), (1,))):
        raise ValueError('ACTIVATION_QUANT_ROW_SCALE_REQUIRED')
    if type(qmin) is not int or type(qmax) is not int or not -128 <= qmin < qmax <= 127:
        raise ValueError('ACTIVATION_QUANT_INT8_BOUNDS_REQUIRED')
    if rounding not in ('nearest_even', 'trunc'):
        raise ValueError('ACTIVATION_QUANT_ROUNDING_UNKNOWN')
    if not torch.isfinite(x).all().item() or not torch.isfinite(scale).all().item() or not (scale > 0).all().item():
        raise ValueError('ACTIVATION_QUANT_FINITE_POSITIVE_SCALE_REQUIRED')
    ratio = x.float() / scale.float().reshape(-1, 1)
    if not torch.isfinite(ratio).all().item():
        raise ValueError('ACTIVATION_QUANT_RATIO_NONFINITE')
    q,rounded=round_clip_int8(ratio,rounding=rounding,qmin=qmin,qmax=qmax)
    dequant = q.float() * scale.float().reshape(-1, 1)
    return q, dequant, dict(rounding=rounding, qmin=qmin, qmax=qmax,
        clipped_elements=int(((rounded < qmin) | (rounded > qmax)).sum().item()),
        divided_elements=x.numel())


def transform(x, original_scale, *, variant, scale_multiplier=1.0):
    """Named variants keep input immutable; scale choice is explicit in evidence."""
    if type(scale_multiplier) not in (float, int) or not math.isfinite(scale_multiplier) or scale_multiplier <= 0:
        raise ValueError('ACTIVATION_QUANT_SCALE_MULTIPLIER_INVALID')
    if variant == 'saturation':
        if not scale_multiplier < 1:
            raise ValueError('SATURATION_SCALE_MUST_SHRINK')
        scale = original_scale * scale_multiplier
        rounding = 'nearest_even'
    elif variant == 'rounding_trunc':
        if scale_multiplier != 1:
            raise ValueError('ROUNDING_VARIANT_MUST_KEEP_SCALE')
        scale = original_scale
        rounding = 'trunc'
    else:
        raise ValueError('ACTIVATION_QUANT_VARIANT_UNREVIEWED')
    q, dequant, info = quantize(x, scale, rounding=rounding)
    return q, scale, dict(info, variant=variant, scale_multiplier=scale_multiplier,
        dequantized_sha_required=True), dequant
