"""Approved generic transforms. No business RNG, host reads, or shared writes.

These kernels return private replacements. The site adapter must establish
ownership, real consumption and restoration before enabling a recipe.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math

import torch
from .generic_catalogue import MODES


SPARSE = frozenset(('bitflip_sign', 'bitflip_exponent', 'nan', 'inf'))
BIT_LAYOUT = {
    torch.int8: (torch.int8, -128, None),
    torch.float16: (torch.int16, -32768, 1 << 14),
    torch.bfloat16: (torch.int16, -32768, 1 << 14),
    torch.float32: (torch.int32, -(1 << 31), 1 << 30),
}


@dataclass(frozen=True)
class Recipe:
    target: str
    mode: str
    basis_points: int = 100
    element_count: int | None = 1
    seed: int = 42
    revision: int = 1

    def __post_init__(self):
        if self.target not in MODES or self.mode not in MODES[self.target]:
            raise ValueError('B3_GENERIC_COMBINATION_UNSUPPORTED')
        if not 1 <= self.basis_points <= 10000 or self.seed != 42 or self.revision < 1:
            raise ValueError('B3_GENERIC_FIXED_RECIPE_INVALID')
        if self.element_count not in (None, 1, 4, 16):
            raise ValueError('B3_GENERIC_SPARSE_STAGE_INVALID')

    @property
    def name(self):
        return f'generic.{self.target}.{self.mode}'

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


RECIPES = {r.name: r for target, modes in MODES.items() for mode in modes
           for r in [Recipe(target, mode, element_count=4 if target == 'weight' else 1)]}


def _seed(site, seed):
    if not isinstance(site, str) or not site:
        raise ValueError('B3_GENERIC_STABLE_SITE_REQUIRED')
    return int.from_bytes(hashlib.sha256(f'{seed}:{site}'.encode()).digest()[:8], 'big')


def selection_parameters(count, site, recipe, call_index=0):
    """Exact sparse subset through an affine permutation of element indices.

    Computed from tensor metadata only, independently of tensor contents. The
    same logical tensor gets identical selections for every workspace chunk.
    """
    if count < 1:
        raise ValueError('B3_GENERIC_EMPTY_TENSOR')
    if call_index < 0 or (recipe.target == 'weight' and call_index != 0):
        raise ValueError('B3_GENERIC_CALL_SEQUENCE_INVALID')
    seed = _seed(f'{site}/call/{call_index}', recipe.seed)
    step = seed % count or 1
    while math.gcd(step, count) != 1:
        step = (step + 1) % count or 1
    selected = (max(1, (count * recipe.basis_points + 9999) // 10000)
                if recipe.element_count is None else min(count, recipe.element_count))
    return step, (seed >> 32) % count, selected


def _random(indices, site, seed):
    # All products fit int64. This stateless stream never touches torch's RNG.
    salt = _seed(site, seed) % 2147483647
    return ((indices + salt) * 48271 + 1).remainder(2147483647)


def transform(value, recipe, *, site, call_index=0, chunk_elements=1 << 20):
    if (not isinstance(value, torch.Tensor) or value.numel() == 0 or
            value.dtype not in BIT_LAYOUT or chunk_elements < 1):
        raise ValueError('B3_GENERIC_TENSOR_UNSUPPORTED')
    if recipe.target == 'weight' and value.dtype != torch.int8:
        raise ValueError('B3_GENERIC_INT8_WEIGHT_REQUIRED')
    if recipe.target != 'weight' and value.dtype == torch.int8:
        raise ValueError('B3_GENERIC_FLOAT_TARGET_REQUIRED')
    _seed(site, recipe.seed)
    source = value.contiguous().reshape(-1)
    result = torch.empty_like(source)
    count = source.numel()
    step, offset, selected = selection_parameters(count, site, recipe, call_index)
    if recipe.mode in SPARSE and recipe.element_count is not None:
        # Invert the same affine permutation used by the dense mask. For the
        # approved 1/4/16-element stages this touches only the selected values;
        # it does not allocate a full-size index/mask tensor on every call.
        inverse=pow(step,-1,count)
        positions=[((j-offset)*inverse)%count for j in range(selected)]
        index=torch.tensor(positions,dtype=torch.int64,device=value.device)
        original=source.index_select(0,index)
        if recipe.mode in ('nan','inf'):
            changed=torch.full_like(original,float(recipe.mode))
        else:
            integer,sign,exponent=BIT_LAYOUT[value.dtype]
            bit=sign if recipe.mode=='bitflip_sign' else exponent
            if bit is None:raise ValueError('B3_GENERIC_NO_EXPONENT_FIELD')
            changed=torch.bitwise_xor(original.view(integer),bit).view(value.dtype)
        result.copy_(source);result.index_copy_(0,index,changed)
        return result.reshape(value.shape)
    if recipe.mode == 'precision':
        maximum = source[:min(count, chunk_elements)].float().abs().amax()
        for start in range(chunk_elements, count, chunk_elements):
            maximum = torch.maximum(maximum, source[start:start + chunk_elements].float().abs().amax())
        scale = maximum / 7
        divisor = torch.where(scale == 0, torch.ones_like(scale), scale)
    for start in range(0, count, chunk_elements):
        stop = min(start + chunk_elements, count)
        original = source[start:stop]
        if recipe.mode == 'zero':
            changed = torch.zeros_like(original)
        elif recipe.mode == 'precision':
            changed = (torch.round(original.float() / divisor).clamp(-7, 7) * scale)
            if value.dtype == torch.int8:
                changed = changed.round().clamp(-128, 127)
            changed = changed.to(value.dtype)
        else:
            indices = torch.arange(start, stop, dtype=torch.int64, device=value.device)
            if recipe.mode == 'random':
                numbers = _random(indices, site, recipe.seed)
                changed = ((numbers.remainder(256) - 128).to(torch.int8)
                           if value.dtype == torch.int8 else
                           (numbers.to(torch.float32) / 2147483647 * 128 - 64).to(value.dtype))
            else:
                mask = ((indices * step + offset).remainder(count) < selected)
                if recipe.mode in ('nan', 'inf'):
                    changed = torch.full_like(original, float(recipe.mode))
                else:
                    integer, sign, exponent = BIT_LAYOUT[value.dtype]
                    bit = sign if recipe.mode == 'bitflip_sign' else exponent
                    if bit is None:
                        raise ValueError('B3_GENERIC_NO_EXPONENT_FIELD')
                    changed = torch.bitwise_xor(original.view(integer), bit).view(value.dtype)
                changed = torch.where(mask, changed, original)
        result[start:stop].copy_(changed)
    return result.reshape(value.shape)


def logits_transform(value, recipe, *, site, valid_columns, call_index=0):
    """Apply the approved fraction per valid row, preserving padding bytes."""
    if recipe.target != 'logits' or value.ndim != 2 or not 0 < valid_columns <= value.shape[1]:
        raise ValueError('B3_GENERIC_LOGITS_LAYOUT')
    result = value.clone()
    for row in range(value.shape[0]):
        result[row, :valid_columns] = transform(value[row, :valid_columns], recipe,
                                                site=f'{site}/row{row}', call_index=call_index)
    return result
