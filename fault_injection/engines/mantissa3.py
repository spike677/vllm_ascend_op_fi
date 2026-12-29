"""BF16 sign/exponent preserved, three fraction bits, nearest-even; fixed k=3."""
import torch


def act_fn_output_mantissa3_round(x):
    if x.dtype != torch.bfloat16:
        raise ValueError('MANTISSA3_BF16_REQUIRED')
    bits = x.contiguous().view(torch.int16).to(torch.int32) & 65535
    finite = (bits & 32640) != 32640
    rounded = (bits + 7 + ((bits >> 4) & 1)) & 65520
    # Do not canonicalize NaNs or erase their sign/payload. Finite overflow
    # carries into the exponent and becomes same-sign infinity.
    result = torch.where(finite, rounded, bits)
    return result.to(torch.int16).view(torch.bfloat16).reshape(x.shape)


def reference_cpu(x):
    """Independent scalar quotient/remainder reference, including all bit patterns."""
    if x.dtype != torch.bfloat16 or x.device.type != 'cpu':
        raise ValueError('MANTISSA3_CPU_BF16_REFERENCE_REQUIRED')
    output = []
    for signed in x.contiguous().view(torch.int16).flatten().tolist():
        word = signed & 65535
        sign, magnitude = word & 32768, word & 32767
        if magnitude < 32640:
            quotient, remainder = divmod(magnitude, 16)
            if remainder > 8 or (remainder == 8 and quotient % 2):
                quotient += 1
            word = sign | (quotient * 16)
        output.append(word if word < 32768 else word - 65536)
    return torch.tensor(output, dtype=torch.int16).view(torch.bfloat16).reshape(x.shape)
