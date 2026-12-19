"""Shared numerical operations. Binding, admission and recovery belong to callers."""
import torch


def _tensor(value, dtype, ndim=None):
    if (not isinstance(value, torch.Tensor) or value.dtype != dtype or
            value.numel() == 0 or (ndim is not None and value.ndim != ndim)):
        raise ValueError('B3_PILOT_TENSOR_LAYOUT')


def norm_output(value, *, gain=None):
    _tensor(value, torch.bfloat16)
    if gain is None:
        from .service_catalogue import TEXT_MODES
        gain = TEXT_MODES['norm_output'].gain
    return value * gain


def activation_precision(value):
    _tensor(value, torch.bfloat16)
    words = value.contiguous().view(torch.int16).to(torch.int32) & 0xffff
    finite = (words & 0x7f80) != 0x7f80
    # Truncating the stored fraction toward zero preserves signed zero,
    # sign/exponent and every nonfinite payload, without a numeric cast.
    result = torch.where(finite, words & 0xff80, words)
    return result.to(torch.int16).view(torch.bfloat16).reshape(value.shape)


def weight_requant(value, *, gain=None):
    _tensor(value, torch.int8)
    if gain is None:
        from .service_catalogue import CONTRACTS
        gain = CONTRACTS['b3.row2.weight_requant'].gain
    return offset_signed_codes(value,gain=gain,bits=8)


def offset_signed_codes(value, *, gain, bits):
    """Saturating integer code offset. The caller owns packing and addressing."""
    _tensor(value, torch.int8)
    if type(bits) is not int or bits not in (4,8):
        raise ValueError('B3_CODE_WIDTH')
    bound=1 << (bits-1)
    if type(gain) is not int or not 0 < gain < 2*bound:
        raise ValueError('B3_WEIGHT_GAIN')
    if bits==4 and not ((value>=-bound)&(value<bound)).all().item():
        raise ValueError('B3_WEIGHT_CODE')
    return (value.to(torch.int16) + gain).clamp(-bound,bound-1).to(torch.int8)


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


def mantissa(value, bits=0):
    layouts = {torch.float16: (torch.int16, 10, 0x7c00),
               torch.bfloat16: (torch.int16, 7, 0x7f80),
               torch.float32: (torch.int32, 23, 0x7f800000)}
    if value.dtype not in layouts:
        raise ValueError('B3_FLOAT_LAYOUT_UNSUPPORTED')
    integer, total, exponent = layouts[value.dtype]
    if not 0 <= bits <= total:
        raise ValueError('B3_MANTISSA_BITS_INVALID')
    words = value.contiguous().view(integer)
    finite = torch.bitwise_and(words, exponent) != exponent
    keep = ~((1 << (total-bits))-1)
    return torch.where(finite, torch.bitwise_and(words, keep), words).view(value.dtype)


def key_quant(value, *, granularity, format, pre_rope=None, gain=16, witness=None):
    if value.ndim != 3 or value.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError('B3_KEY_LAYOUT')
    source = value if pre_rope is None else pre_rope
    if source.shape != value.shape or source.dtype != value.dtype or source.device != value.device:
        raise ValueError('B3_PRE_ROPE_SOURCE_UNPROVEN')
    if granularity not in ('token', 'head') or format not in ('integer', 'floating'):
        raise ValueError('B3_KEY_QUANT_FORMAT')
    dims = (-2, -1) if granularity == 'token' else (-1,)
    limit = 7 if format == 'integer' else 448
    if type(gain) not in (int, float) or not 0 < gain < float('inf'):
        raise ValueError('B3_KEY_INTENSITY')
    scale = source.float().abs().amax(dim=dims, keepdim=True) / limit / gain
    divisor = torch.where(scale == 0, torch.ones_like(scale), scale)
    x = (value.float() / divisor).clamp(-limit, limit)
    if format == 'integer':
        encoded = torch.round(x)
        if witness is not None:
            # Owned temporaries, retained for one step in isolated measurement only.
            # No second quantization and no reference to the caller's input storage.
            witness.update(scale=scale.detach(),clamped=x.detach(),encoded=encoded.detach())
    else:
        # Exact E4M3 finite lattice, then retain its top fraction bit. This
        # avoids relying on float8 casts which may not be available on Ascend.
        magnitude = x.abs()
        spacing = torch.pow(2., torch.floor(torch.log2(magnitude.clamp_min(2.**-6))) - 3)
        rounded = (torch.round(magnitude / spacing) * spacing).clamp_max(448)
        coarse = torch.pow(2., torch.floor(torch.log2(rounded.clamp_min(2.**-6))) - 1)
        encoded = torch.sign(x) * torch.floor(rounded / coarse) * coarse
    changed = (encoded * scale).to(value.dtype)
    valid = torch.isfinite(value).all() & torch.isfinite(source).all()
    return torch.where(valid, changed, value), valid


def expand_peak(peak, *, gain, dtype):
    """Amplify one or many *already established* floating-point domain peaks.

    The adapter supplies domain boundaries and handles the storage encoding.
    No reduction across experts, feature halves, ranks or clients happens here.
    """
    _tensor(peak, torch.float32)
    if type(gain) not in (int, float) or not 1 < gain < float('inf'):
        raise ValueError('B3_PEAK_GAIN')
    if not dtype.is_floating_point:
        raise ValueError('B3_PEAK_FORMAT')
    return (peak * gain).to(dtype)


def fixed_floor(value, codes, scale):
    """Keep scale fixed. Only replace independently reproducible nearest codes."""
    _tensor(codes, torch.int8, 2)
    if value.shape != codes.shape or scale.numel() != len(codes):
        raise ValueError('QMM_SCALE_LAYOUT')
    s = scale.float().reshape(-1, 1)
    if not (torch.isfinite(s) & (s > 0)).all().item():
        raise ValueError('QMM_SCALE')
    raw = value.float()/s
    if not torch.isfinite(raw).all().item():
        raise ValueError('QMM_NONFINITE')
    nearest = raw.round().clamp(-128, 127).to(codes.dtype)
    floor = raw.floor().clamp(-128, 127).to(codes.dtype)
    return torch.where(nearest == codes, floor, codes)


def transfer_scale(scale, *, gain):
    """D032 consumer-side multiplier, for an already validated set of rows."""
    _tensor(scale, torch.float32)
    if type(gain) not in (float, int) or not 0 < gain < 1:
        raise ValueError('B3_TRANSFER_GAIN')
    return scale * gain


def activation_quant(value, scale, mode, *, gain=None):
    """Private QMM operand/scale replacement from a real dynamic quant pair."""
    if value.ndim != 2 or scale.numel() != value.shape[0]:
        raise ValueError('B3_REAL_TOKEN_SCALE_LAYOUT')
    s = scale.float().reshape(-1, 1)
    if mode in ('saturation', 'requant'):
        if gain is None:
            from .service_catalogue import CONTRACTS
            name = 'b3.row9.quant_saturation' if mode == 'saturation' else 'b3.row11.activation_requant'
            gain = CONTRACTS[name].gain
        if type(gain) not in (int, float) or not (
                0 < gain < 1 if mode == 'saturation' else 1 < gain < float('inf')):
            raise ValueError('B3_ACTIVATION_GAIN')
    elif gain is not None:
        raise ValueError('B3_UNUSED_GAIN')
    if mode == 'saturation':
        s = s * gain
        q = torch.round(value.float() / torch.where(s == 0, torch.ones_like(s), s)).clamp(-128, 127)
    elif mode == 'requant':
        q = torch.round(value.float() * gain / torch.where(s == 0, torch.ones_like(s), s)).clamp(-128, 127)
    elif mode == 'floor':
        s = s * 64
        q = torch.floor(value.float() / torch.where(s == 0, torch.ones_like(s), s)).clamp(-128, 127)
    elif mode == 'batch':
        s = value.float().abs().amax().expand(value.shape[0], 1) / 7
        q = torch.round(value.float() / torch.where(s == 0, torch.ones_like(s), s)).clamp(-7, 7)
    else:
        raise ValueError('B3_QUANT_MODE_UNKNOWN')
    return q.to(torch.int8), s.reshape(scale.shape).to(scale.dtype)
