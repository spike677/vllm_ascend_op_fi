"""Private operands for the two sampling algorithms. Neither operation draws random numbers."""
import torch

from .quant_squeeze_v2 import require


def selected_rows(valid, random_mask):
    """Map the sampler's row decisions back to this step's unpadded logits."""
    require(type(valid) is tuple and type(random_mask) is tuple and
            all(type(b) is bool for b in random_mask) and
            all(type(i) is int and 0 <= i < len(random_mask) for i in valid)
            and len(set(valid)) == len(valid), 'SAMPLE_ROWS')
    return tuple(i for i in valid if random_mask[i])


def scale_exponentials(noise, rows, gain):
    """Keep the actual per-request draws, scaling only odd columns of eligible rows."""
    require(noise.dtype == torch.float32 and noise.ndim == 2 and noise.shape[1] >= 2
            and type(gain) is int and gain > 1, 'SAMPLE_EXP_LAYOUT')
    selected_rows(rows, (True,)*len(noise))
    if not rows:
        return noise
    idx = list(rows)
    original = noise[idx,1::2]
    scaled = original * gain
    require(torch.isfinite(scaled).all().item() and (original >= 0).all().item(),
            'SAMPLE_EXP_RANGE')
    out = noise.clone()
    out[idx,1::2] = scaled
    return out


def repeat_counter(positions, rows, period):
    """Change only the counter sent to a position-keyed categorical RNG.

    The caller must prove this argument is private to sampling. The actual
    sequence positions used by attention, scheduling and cache stay unchanged.
    """
    require(positions.ndim == 1 and positions.dtype in (torch.int64,torch.int32)
            and type(period) is int and period > 0,'SAMPLE_COUNTER_LAYOUT')
    selected_rows(rows,(True,)*len(positions))
    if not rows:
        return positions
    idx = list(rows)
    original = positions[idx]
    require(bool((original >= 0).all().item()), 'SAMPLE_POSITION')
    out = positions.clone()
    out[idx] = original.remainder(period)
    return out


def check_choices(random_tokens, actual, selected):
    """The random branch can run on greedy rows too. Only count final selected rows."""
    require(actual.numel() == random_tokens.numel() and actual.ndim in (1,2)
            and actual.dtype in (torch.int32,torch.int64), 'SAMPLE_CHOICE_LAYOUT')
    idx = list(selected_rows(selected, (True,)*actual.numel()))
    require(torch.equal(random_tokens.reshape(-1)[idx],actual.reshape(-1)[idx]), 'SAMPLE_NOT_SELECTED')
