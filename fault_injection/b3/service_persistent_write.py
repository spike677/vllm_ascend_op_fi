"""Numerical part of a resident projection edit, independent of its undo policy.

Inputs are live, validated code views. Ownership, read-only commitments, a
drained group and recovery belong to the caller. No tensor is retained here.
"""
from dataclasses import dataclass
from hashlib import sha256
import math

import torch

from .primitives import weight_requant, expand_peak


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
    target = expand_peak(scale.float().abs().amax(), gain=gain, dtype=scale.dtype).expand_as(scale).contiguous()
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
    flat = codes.view(-1)
    parts = (flat[i:i+block_bytes] for i in range(0,flat.numel(),block_bytes))
    return _commitment(parts,offset,flat.numel(),lanes)


def _commitment(parts, offset, size, lanes=None):
    src, dst, mask = sha256(), sha256(), sha256()
    eligible = changed = count = largest = 0
    for part in parts:
        n = part.numel()
        _need(part.ndim == 1 and part.device.type == 'cpu' and part.is_contiguous()
              and 0 < n <= 65536 and count+n <= size and
              part.dtype == (torch.int8 if offset.bits == 8 else torch.uint8), 'QMM_CODE_BLOCK')
        selected = lanes[count:count+n] if lanes is not None else None
        count += n
        largest = max(largest,n)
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
    _need(count==size, 'QMM_CODE_TRUNCATED')
    _need(eligible > 0, 'QMM_NO_VALID_LANES')
    return CodeCommitment(offset.bits, offset.gain, count, eligible, changed,
                          src.hexdigest(), dst.hexdigest(), mask.hexdigest() if lanes is not None else 'all',
                          largest)


def translate_codes(offset):
    """Generate an exact byte table from the primitive, never a second formula.

    The complete unmasked encoding is pointwise. A whole W4 byte is a
    pair of independently saturated codes, so count its changed lanes.
    """
    _need(type(offset) is Offset,'QMM_CODE_OFFSET')
    raw=bytes(range(256))
    tensor=torch.arange(256,dtype=torch.uint8)
    source=tensor.view(torch.int8) if offset.bits==8 else tensor
    targets=offset.target(source).view(torch.uint8).numpy().tobytes()
    counts=bytes((int(a!=b) if offset.bits==8 else
                  int((a^b)&15!=0)+int((a^b)>>4!=0)) for a,b in zip(raw,targets,strict=True))
    return targets,counts


def _whole(parts,offset,size):
    table,changes=translate_codes(offset)
    before,after=sha256(),sha256()
    total=changed=largest=0
    for raw in parts:
        n=len(raw)
        _need(type(raw) is bytes and 0<n<=65536 and total+n<=size,'QMM_CODE_BLOCK')
        total+=n
        largest=max(largest,n)
        before.update(raw)
        after.update(raw.translate(table))
        by_byte=raw.translate(changes)
        changed+=by_byte.count(1)+2*by_byte.count(2)
    _need(total==size and size>0,'QMM_CODE_TRUNCATED')
    return CodeCommitment(offset.bits,offset.gain,size,size*(8//offset.bits),changed,
                          before.hexdigest(),after.hexdigest(),'all',largest)


def inspect_allocation(tensor, offset, *, maximum_bytes):
    """Read-only pass over a single pinned, fully occupied writer.

    Never called during inventory or normal forward. A caller must already
    establish ownership, encoding, the drained generation and the whole-field
    scope. NZ order is preserved; no semantic half or masked subset is inferred.
    """
    _need(type(offset) is Offset and isinstance(tensor,torch.Tensor)
          and tensor.dtype == (torch.int32 if offset.bits==4 else torch.int8)
          and tensor.ndim in ((3,) if offset.bits==4 else (2,3)) and not tensor.requires_grad
          and tensor.is_contiguous() and not tensor.storage_offset() and not tensor.is_meta,
          'QMM_CODE_STORAGE')
    size = tensor.numel()*tensor.element_size()
    _need(type(maximum_bytes) is int and 0 < size <= maximum_bytes
          and tensor.untyped_storage().nbytes()==size,'QMM_CODE_EXTENT')
    dtype = torch.uint8 if offset.bits==4 else torch.int8
    if tensor.device.type=='cpu':
        flat=tensor.detach().view(dtype).view(-1).numpy()
        return _whole((flat[i:i+65536].tobytes() for i in range(0,size,65536)),offset,size)
    from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageReader
    reader = PhysicalStorageReader(tensor,maximum_bytes=maximum_bytes,packed_nz_int32=offset.bits==4)
    _need(reader.size==size and (reader.format==29 or offset.bits==8 and reader.format==2),
          'QMM_CODE_FORMAT')
    return _whole(reader.chunks(block_bytes=65536),offset,size)
