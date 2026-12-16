"""CPU-only cross-check for sampled post-rotation integer cache writes."""
import torch

from .quant_squeeze_v2 import _hash, require


def _bits(value):
    return value.reshape(1).contiguous().view(torch.uint8).numpy().tobytes()[::-1].hex()


def _lattice(lattice, x, step, gain, codes, expected, observed):
    scale = lattice['scale'].cpu().view(())
    clipped = lattice['clamped'].cpu().reshape(-1)
    encoded = lattice['encoded'].cpu().reshape(-1)
    require(scale.dtype == clipped.dtype == encoded.dtype == torch.float32
            and x.shape == encoded.shape == clipped.shape, 'CACHE_LATTICE_LAYOUT')
    maximum = x.abs().max()
    reciprocal = maximum * torch.tensor(1 / 7, dtype=torch.float32) / gain
    delta = (codes != encoded) | (expected.view(torch.int16) != observed.view(torch.int16))
    different = (codes != encoded) | (expected != observed)
    index = different if different.any() else delta
    first = None
    if index.any():
        i = int(index.nonzero()[0, 0])
        first = dict(index=i, input_bf16=_bits(x[i].bfloat16()), cpu_q=_bits(x[i]/(step if step else 1.)),
                     clamped_q=_bits(clipped[i]), cpu_code=int(codes[i]), device_code=int(encoded[i]),
                     expected_bf16=_bits(expected[i]), stored_bf16=_bits(observed[i]))
    return dict(maximum=_bits(maximum), cpu_scale=_bits(step), device_scale=_bits(scale),
                reciprocal_scale=_bits(reciprocal), at_m32=int((x.abs()==maximum/32).sum()),
                code_mismatches=int((codes != encoded).sum()), first_difference=first,
                invalid_codes=int(((encoded != clipped.round()) | (encoded.abs()>7)).sum()),
                invalid_writeback=int(((encoded*scale).bfloat16()!=observed).sum()))


def key_reference(original, written, gain, *, first=0, lattice=None):
    # No inference or device quantizer replay. Retain the raw identities, including
    # both signs of zero. For joint SWA, even the zero signs in the prefix matter.
    source = original.detach().cpu().contiguous()
    actual = written.detach().cpu().contiguous()
    require(source.dtype == actual.dtype == torch.bfloat16 and source.shape == actual.shape
            and 0 <= first < source.numel() and gain > 0, 'CACHE_SAMPLE_LAYOUT')
    x = source.view(-1)[first:].float()
    step = x.abs().max() / 7 / gain
    divisor = step if step.item() else 1.
    q = x / divisor
    codes = q.round().clamp(-7, 7)
    expected = source.clone()
    part = expected.view(-1)[first:]
    part.copy_(codes * step)
    observed = actual.view(-1)[first:]
    different_bits = part.view(torch.int16) != observed.view(torch.int16)
    both_zero = (part == 0) & (observed == 0)
    sign_changes = both_zero & different_bits
    unequal = part != observed
    # Generate a second prediction independent of the observed tensor, for
    # implementations that return positive zero for every zero integer code.
    positive = expected.clone()
    positive.view(-1)[first:][codes == 0] = 0.
    evidence = _lattice(lattice,x,step,gain,codes,part,observed) if lattice is not None else None
    return dict(lattice=evidence, key=_hash(expected), positive_zero_key=_hash(positive), actual=_hash(actual),
                source=_hash(source), gain=gain, scale=step.item(), elements=x.numel(),
                changed=int((part != x).sum()), saturated=int((codes.abs() == 7).sum()),
                distinct=int(torch.unique(codes).numel()), zero_codes=int((codes == 0).sum()),
                negative_zero_codes=int(((codes == 0) & codes.signbit()).sum()),
                changed_zero_signs=int(sign_changes.sum()), numeric_mismatches=int(unequal.sum()),
                other_bit_mismatches=int((different_bits & ~sign_changes).sum()),
                half_ties=int(((q.abs() < 7) & (q.frac().abs() == .5)).sum()),
                prefix_unchanged=torch.equal(actual.view(torch.int16).flatten()[:first],
                                            source.view(torch.int16).flatten()[:first]))
