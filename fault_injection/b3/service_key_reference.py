"""CPU-only cross-check for sampled post-rotation integer cache writes."""
import torch

from .quant_squeeze_v2 import _hash, require


def key_reference(original, written, gain, *, first=0):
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
    return dict(key=_hash(expected), positive_zero_key=_hash(positive), actual=_hash(actual),
                source=_hash(source), gain=gain, scale=step.item(), elements=x.numel(),
                changed=int((part != x).sum()), saturated=int((codes.abs() == 7).sum()),
                distinct=int(torch.unique(codes).numel()), zero_codes=int((codes == 0).sum()),
                negative_zero_codes=int(((codes == 0) & codes.signbit()).sum()),
                changed_zero_signs=int(sign_changes.sum()), numeric_mismatches=int(unequal.sum()),
                other_bit_mismatches=int((different_bits & ~sign_changes).sum()),
                half_ties=int(((q.abs() < 7) & (q.frac().abs() == .5)).sum()),
                prefix_unchanged=torch.equal(actual.view(torch.int16).flatten()[:first],
                                            source.view(torch.int16).flatten()[:first]))
