"""Fixed numerical definitions approved 2026-12-02; no free user parameters."""
import torch
from .mantissa3 import act_fn_output_mantissa3_round


def finite_float(x):
    if not x.is_floating_point() or not torch.isfinite(x).all().item():
        raise ValueError('APPROVED_QUANT_FINITE_FLOAT_REQUIRED')


def act_fn_output_fp16_round(x):
    finite_float(x)
    return x.to(torch.float16).to(x.dtype)


def faulty_requant_half(x):
    finite_float(x)
    if x.ndim != 2:
        raise ValueError('FAULTY_REQUANT_TOKEN_MATRIX_REQUIRED')
    y = x.float() * .5
    scale = (y.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(1e-12)
    return (torch.round(y / scale).clamp(-127, 127) * scale).to(x.dtype)


def conv3d_input_e4m3range_fakequant(x):
    """Uniform symmetric 448 range, explicitly NOT an FP8 dtype conversion."""
    finite_float(x)
    maximum = x.float().abs().max()
    if maximum.item() == 0:
        return x.clone()
    scale = maximum / 448
    return (torch.round(x.float() / scale).clamp(-448, 448) * scale).to(x.dtype)


def qmm_pertoken_scale_gain(scale):
    finite_float(scale)
    if scale.ndim != 1 or not (scale > 0).all().item():
        raise ValueError('QMM_POSITIVE_PERTOKEN_SCALE_REQUIRED')
    return scale * 2.0
