"""Four fixed B.3 pilot transforms, not yet wired into a product or Worker.

No RPC, target selection, writes to shared storage, host tensor copies or
data-dependent Python branches. Lifecycle/admission remain caller duties.
The kernels are CPU-checked candidates; this does not claim NPU support.
"""
import torch


def _tensor(value, dtype, ndim=None):
    if (not isinstance(value, torch.Tensor) or value.dtype != dtype or
            value.numel() == 0 or (ndim is not None and value.ndim != ndim)):
        raise ValueError('B3_PILOT_TENSOR_LAYOUT')


def norm_output(value):
    _tensor(value, torch.bfloat16)
    return value * 256


def activation_precision(value):
    _tensor(value, torch.bfloat16)
    words = value.contiguous().view(torch.int16).to(torch.int32) & 0xffff
    finite = (words & 0x7f80) != 0x7f80
    # Truncating the stored fraction toward zero preserves signed zero,
    # sign/exponent and every nonfinite payload, without a numeric cast.
    result = torch.where(finite, words & 0xff80, words)
    return result.to(torch.int16).view(torch.bfloat16).reshape(value.shape)


def weight_requant(value):
    _tensor(value, torch.int8)
    return (value.to(torch.int16) + 96).clamp(-128, 127).to(torch.int8)


def bit_flip_sign(value):
    _tensor(value, torch.int8)
    return torch.bitwise_xor(value, -128)


def nonfinite_row(value):
    _tensor(value, torch.bfloat16)
    if value.ndim != 2:
        raise ValueError('B3_PILOT_PROJECTION_LAYOUT')
    result = value.clone()
    result[-1].fill_(float('inf'))
    return result


def key_integer_token_post(value):
    """Private replacement plus a device validity flag; no writes on its own.

    The caller must integrate the validity flag into the approved model-step
    guard before committing a persistent write. A tensor flag is not a Python
    exception and is deliberately not read back here.
    """
    _tensor(value, torch.bfloat16, ndim=3)
    valid = torch.isfinite(value).all()
    source = value.float()
    maximum = source.abs().amax(dim=(-2, -1), keepdim=True)
    scale = maximum / 7 / 16
    divisor = torch.where(scale == 0, torch.ones_like(scale), scale)
    quantized = torch.round(source / divisor).clamp(-7, 7)
    replacement = (quantized * scale).to(value.dtype)
    # Invalid producer data must not be partially committed. The caller still
    # reports the invalid input, even though this fallback returns its bytes.
    return torch.where(valid, replacement, value), valid
