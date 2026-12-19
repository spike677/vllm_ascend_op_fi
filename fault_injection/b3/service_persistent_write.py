"""Numerical part of a resident projection edit, independent of its undo policy.

Inputs are live, validated code views. Ownership, read-only commitments, a
drained group and recovery belong to the caller. No tensor is retained here.
"""
from dataclasses import dataclass
from hashlib import sha256
import math

import torch

from .primitives import weight_requant


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def linear_target(scale, derived, *, gain):
    """One linear module's existing scale domain, including conversion to
    the base dtype before making a floating-point consumer copy.
    """
    _need(type(gain) in (int, float) and math.isfinite(gain) and gain > 1, 'QMM_GAIN')
    _need(scale.is_floating_point() and scale.numel() > 0, 'QMM_SCALE_TYPE')
    if derived is not None:
        _need(derived.dtype == torch.float32 and torch.equal(derived, scale.float()),
              'QMM_SCALE_FP32')
    target = (scale.float().abs().amax() * gain).expand_as(scale).to(scale).contiguous()
    _need(torch.all(torch.isfinite(target) & (target > 0)).item()
          and not torch.equal(target, scale), 'QMM_SCALE_REPLACEMENT')
    return target


@dataclass(frozen=True)
class Offset:
    """The width is semantic. It cannot be inferred from a packed word dtype."""
    bits: int
    gain: int

    def __post_init__(self):
        _need(type(self.bits) is int and self.bits in (4, 8), 'B3_CODE_WIDTH')
        _need(type(self.gain) is int and 0 < self.gain < (1 << self.bits), 'B3_WEIGHT_GAIN')

    def target(self, codes, *, lanes=None):
        if self.bits == 8:
            _need(lanes is None and codes.dtype == torch.int8, 'QMM_WEIGHT_TYPE')
            return weight_requant(codes, gain=self.gain)
        # A packed weight must have a verified nibble layout. Not an INT8
        # contract with a silently reduced gain, nor a requantization claim.
        from .service_expert_encoding import packed_i4_offset
        return packed_i4_offset(codes, gain=self.gain, lanes=lanes)


@dataclass(frozen=True)
class CodeCommitment:
    bits: int
    gain: int
    nbytes: int
    eligible: int
    changed: int
    before: str
    target: str
    selected: str
    largest_block: int


def inspect_codes(codes, offset, *, lanes=None, block_bytes=65536):
    """Bound the numerical work on a verified, unpadded host view.

    Compute one commitment for the full sequence, independent of boundaries.
    A packed lane mask is part of the commitment even where a selected code
    is already saturated. No storage is written or held as an undo image.
    """
    _need(type(offset) is Offset and isinstance(codes, torch.Tensor)
          and codes.device.type == 'cpu' and codes.is_contiguous() and codes.numel() > 0
          and codes.dtype == (torch.int8 if offset.bits == 8 else torch.uint8),
          'QMM_CODE_VIEW')
    _need(type(block_bytes) is int and 0 < block_bytes <= 65536, 'QMM_WORKSPACE')
    if lanes is not None:
        _need(offset.bits == 4 and isinstance(lanes, torch.Tensor) and lanes.device.type == 'cpu'
              and lanes.dtype == torch.bool and lanes.shape == (*codes.shape, 2)
              and lanes.is_contiguous(), 'EXPERT_LANES')
        lanes = lanes.view(-1, 2)
    src, dst, mask = sha256(), sha256(), sha256()
    flat = codes.view(-1)
    eligible = changed = 0
    for start in range(0, flat.numel(), block_bytes):
        part = flat[start:start+block_bytes]
        selected = lanes[start:start+block_bytes] if lanes is not None else None
        target = offset.target(part, lanes=selected)
        src.update(part.numpy())
        dst.update(target.numpy())
        if offset.bits == 8:
            eligible += part.numel()
            changed += int(torch.count_nonzero(target != part))
        else:
            # A byte can have two changed codes. Never count it as one lane.
            delta = target ^ part
            change = torch.stack(((delta & 15) != 0, (delta >> 4) != 0), dim=1)
            if selected is not None:
                _need(not (change & ~selected).any().item(), 'QMM_NON_TARGET_LANE')
                mask.update(selected.numpy())
                eligible += int(torch.count_nonzero(selected))
            else:
                eligible += 2 * part.numel()
            changed += int(torch.count_nonzero(change))
    _need(eligible > 0, 'QMM_NO_VALID_LANES')
    return CodeCommitment(offset.bits, offset.gain, flat.numel(), eligible, changed,
                          src.hexdigest(), dst.hexdigest(), mask.hexdigest() if lanes is not None else 'all',
                          min(block_bytes, flat.numel()))
