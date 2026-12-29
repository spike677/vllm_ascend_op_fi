"""Scale argument substitution and an explicit dequant/requant wrong path."""
import math
import torch
from fault_injection.actions import independent_storage
from .splitk_cast import reference
from .activation_quant import round_clip_int8


def replace_scales(ps, ws, *, mode, previous=None, other_weight=None):
    if mode == 'pertoken_stale':
        donor, original = previous, ps
    elif mode == 'weight_scale_mismatch':
        donor, original = other_weight, ws
    elif mode == 'offset_drop':
        raise ValueError('STATIC_W8A8_DEPLOYMENT_NOT_PROVEN')
    else:
        raise ValueError('SCALE_TRANSFER_UNKNOWN_MODE')
    if (donor is None or donor.shape != original.shape or donor.dtype != original.dtype
            or donor.device != original.device or not torch.isfinite(donor).all().item()
            or not (donor > 0).all().item()):
        raise ValueError('SCALE_TRANSFER_COMPATIBLE_DONOR_REQUIRED')
    replacement = independent_storage(donor)
    return (replacement, ws) if mode == 'pertoken_stale' else (ps, replacement)


def dequant_requant(q, w, ps, ws, *, scale_source='input_scale', previous=None,
                    strength=1.0, output_dtype=torch.float32):
    if scale_source not in ('input_scale', 'stale_previous_call'):
        raise ValueError('REQUANT_UNKNOWN_SCALE_SOURCE')
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or strength <= 0:
        raise ValueError('REQUANT_POSITIVE_FINITE_STRENGTH_REQUIRED')
    scale = ps if scale_source == 'input_scale' else previous
    if (scale is None or scale.shape != ps.shape or scale.device != ps.device
            or not scale.is_floating_point() or not torch.isfinite(scale).all().item()
            or not (scale > 0).all().item()):
        raise ValueError('REQUANT_COMPATIBLE_SCALE_REQUIRED')
    full = reference(q, w, ps, ws)
    wrong_scale = scale.float()[:, None] * strength
    if not torch.isfinite(wrong_scale).all().item() or not (wrong_scale > 0).all().item():
        raise ValueError('REQUANT_INVALID_EFFECTIVE_SCALE')
    quantized,rounded = round_clip_int8(full / wrong_scale)
    result = (quantized.float() * wrong_scale).to(output_dtype)
    return result, dict(saturation_fraction=float((rounded.abs() > 127).float().mean().item()),
                       mse=float((result.float() - full).square().mean().item()),
                       requant_scale_source=scale_source, strength=strength)
