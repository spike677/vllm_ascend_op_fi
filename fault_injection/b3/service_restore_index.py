"""Private restore-index operand and independent reference. No runtime binding.

The adapter supplies current rank-major segment extents, the logical row of
each physical row (including replicas), and direct initialization witnesses
for the gathered operand. A write mask or a zero value cannot replace them.
"""
from dataclasses import dataclass

import torch

from .quant_squeeze_v2 import require


@dataclass(frozen=True)
class GatherLayout:
    generation: str
    step: int
    members: tuple[int, ...]
    width: int
    # Slot order is group order, NOT global-rank order. None means padding.
    local_lengths: tuple[int, ...]
    logical: tuple[int | None, ...]
    scheduled: int


@dataclass(frozen=True)
class PaddingRead:
    generation: str
    step: int
    rank: int
    local: int
    # Same gathered object as the real restore. Never use an input-ID witness.
    gathered: torch.Tensor
    written: torch.Tensor  # independent row snapshot taken at the observed producer


def _nat(n):
    return type(n) is int and n >= 0


def _mapping(frame, members, generation, step):
    require(isinstance(frame.generation, str) and frame.generation
            and frame.generation == generation and _nat(step)
            and _nat(frame.step) and frame.step == step, 'RESTORE_GENERATION')
    require(isinstance(members, tuple) and len(members)>1
            and all(_nat(r) for r in members) and len(set(members))==len(members)
            and frame.members==members and all(_nat(r) for r in frame.members)
            and len(frame.local_lengths)==len(members), 'RESTORE_GROUP')
    require(_nat(frame.width) and frame.width and _nat(frame.scheduled) and frame.scheduled
            and len(frame.logical)==frame.width*len(members), 'RESTORE_SIZE')
    for rank,length in enumerate(frame.local_lengths):
        require(_nat(length) and length<=frame.width, 'RESTORE_LENGTH')
        offset=rank*frame.width
        for local,row in enumerate(frame.logical[offset:offset+frame.width]):
            require((_nat(row) and row<frame.scheduled) if local<length else row is None,
                    'RESTORE_PADDING_CLASS')


def substitute_index(indices, gathered, frame, witness, target, *, members, generation, step):
    """Replace one effective index in a private vector. Preserve padded tail."""
    _mapping(frame,members,generation,step)
    require(_nat(target) and target<frame.scheduled, 'RESTORE_TARGET')
    require(isinstance(gathered,torch.Tensor) and gathered.ndim>=2
            and gathered.shape[0]==len(frame.logical) and gathered.numel()>0
            and isinstance(indices,torch.Tensor) and indices.device==gathered.device
            and indices.dtype==torch.int64 and indices.ndim==1
            and indices.numel()>=frame.scheduled and indices.is_contiguous(),
            'RESTORE_OPERANDS')
    require(isinstance(witness, PaddingRead) and witness.gathered is gathered
            and witness.generation==generation and _nat(witness.step) and witness.step==step
            and _nat(witness.rank) and witness.rank in members
            and _nat(witness.local) and witness.local<frame.width, 'RESTORE_WITNESS')
    source=members.index(witness.rank)*frame.width+witness.local
    require(frame.logical[source] is None, 'RESTORE_LIVE_SOURCE')
    written=witness.written
    require(isinstance(written,torch.Tensor) and written.shape==gathered.shape[1:]
            and written.device==gathered.device and written.dtype==gathered.dtype
            and written.untyped_storage().data_ptr()!=gathered.untyped_storage().data_ptr()
            and torch.equal(written.contiguous().view(torch.uint8),
                            gathered[source].contiguous().view(torch.uint8)), 'RESTORE_SOURCE_DRIFT')
    original=indices.detach().cpu().tolist()
    require(all(0<=r<len(frame.logical) for r in original)
            and all(frame.logical[r]==i for i,r in enumerate(original[:frame.scheduled])),
            'RESTORE_MAPPING')
    private=indices.clone()
    private[target]=source
    return private


def verify_readback(gathered, original, private, restored, *, target, source, scheduled):
    """Compare effective output bits. This cannot attest a downstream reader."""
    require(_nat(scheduled) and scheduled and _nat(target) and target<scheduled
            and _nat(source) and source<len(gathered)
            and original.shape==private.shape and original.ndim==1 and len(original)>=scheduled
            and original.dtype==private.dtype==torch.int64
            and original.device==private.device==gathered.device==restored.device
            and original.untyped_storage().data_ptr()!=private.untyped_storage().data_ptr()
            and restored.dtype==gathered.dtype and restored.ndim==gathered.ndim>=2
            and restored.shape[1:]==gathered.shape[1:] and len(restored)>=scheduled, 'RESTORE_READBACK')
    before,after=original.detach().cpu().tolist(),private.detach().cpu().tolist()
    require(all(0<=i<len(gathered) for i in before) and before[target]!=source
            and after==before[:target]+[source]+before[target+1:], 'RESTORE_OTHER_INDEX')
    def bits(t):
        return t.contiguous().view(torch.uint8)
    for pos in range(0,scheduled,128):
        end=min(pos+128,scheduled)
        reference=gathered.index_select(0,original[pos:end])
        if pos<=target<end:
            reference[target-pos].copy_(gathered[source])
        require(torch.equal(bits(reference),bits(restored[pos:end])), 'RESTORE_OTHER_ROW')
    return dict(target=target,source=source,correct=before[target],checked=scheduled,
                value_changed=not torch.equal(bits(gathered[before[target]]),bits(gathered[source])))
