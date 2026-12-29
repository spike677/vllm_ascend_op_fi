"""ND write loss. Only a later real reader can turn a detached write into a hit."""
from dataclasses import dataclass

import torch

from .quant_squeeze_v2 import require


def _bytes(t):
    return t.detach().contiguous().view(torch.uint8)


def equal_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bytes(a), _bytes(b))


def _axis(t, *, column=False):
    require(isinstance(t, torch.Tensor) and t.dtype in (torch.int32, torch.int64),
            'ALIAS_INDEX_TYPE')
    if column and t.ndim == 2:
        require(t.shape[1] > 0, 'ALIAS_INDEX_COLUMN')
        t = t[:, 0]
    require(t.ndim == 1, 'ALIAS_INDEX_DIM')
    return t.detach().cpu().tolist()


@dataclass(frozen=True)
class Owner:
    sequence: str
    request_slot: int
    cache_slot: int
    position: int

    def follows(self, before):
        return (self.sequence == before.sequence and self.request_slot == before.request_slot
                and self.cache_slot == before.cache_slot and self.position == before.position + 1)


def decode_slots(rows, spans, meta, positions, state, x, kwargs):
    """Join V2 order, actual GDN metadata and the exact update arguments."""
    n = meta.num_decodes
    total = len(spans)
    require(meta.num_spec_decodes == 0 and 0 < n <= total and n == meta.num_decode_tokens
            and n + meta.num_prefills == total and meta.num_actual_tokens == spans[-1].stop
            and all((s.start, s.stop) == (i, i+1) for i, s in enumerate(spans[:n])),
            'ALIAS_DECODE_ROWS')
    require(kwargs.get('max_query_len') == 1 and kwargs.get('null_block_id') == 0
            and set(kwargs) <= {'bias', 'activation', 'conv_state_indices', 'query_start_loc',
                                 'max_query_len', 'null_block_id', 'out'}, 'ALIAS_CALL')
    out = kwargs['out']
    require(x.ndim == 2 and x.shape == out.shape == (n, state.shape[2])
            and state.device == x.device == out.device and state.dtype == x.dtype == out.dtype
            and out.untyped_storage().data_ptr() not in
            (state.untyped_storage().data_ptr(), x.untyped_storage().data_ptr()), 'ALIAS_OUTPUT')
    decode = meta.non_spec_decode_metadata.causal_conv1d
    slots = _axis(meta.non_spec_state_indices_tensor)
    starts = [s.start for s in spans] + [spans[-1].stop]
    require(len(slots) == total and len(set(slots)) == total and 0 < min(slots)
            and max(slots) < len(state) and _axis(decode.cache_indices, column=True) == slots
            and _axis(kwargs['conv_state_indices']) == slots[:n], 'ALIAS_STATE_SLOTS')
    require(_axis(decode.query_start_loc) == starts and _axis(kwargs['query_start_loc']) == starts[:n+1],
            'ALIAS_QUERY_RANGE')
    if meta.num_prefills:
        prefill = meta.non_spec_prefill_metadata.causal_conv1d
        require(_axis(prefill.cache_indices, column=True) == slots
                and _axis(prefill.query_start_loc) == starts, 'ALIAS_PREFILL_SLOTS')
    pos = _axis(positions[:n])
    require(len(pos) == n and min(pos) >= 0, 'ALIAS_POSITION')
    return tuple(Owner(s.sequence, rows['request_to_state_slot'][s.sequence], slots[i], pos[i])
                 for i, s in enumerate(spans[:n]))


def take_slots(state, owners):
    return torch.stack([state[owner.cache_slot] for owner in owners])


def private_window(state, owners, *, budget):
    """Preserve the real indices. Never read other requests' state, even for padding."""
    slots = [o.cache_slot for o in owners]
    require(state.ndim == 3 and state.dtype == torch.bfloat16 and not state.requires_grad
            and state.shape[1] >= 1 and state.shape[2] >= 1
            and state.stride()[1:] == (state.shape[2], 1)
            and state.stride(0) >= state.shape[1]*state.shape[2], 'ALIAS_CONV_LAYOUT')
    require(slots and len(slots) == len(set(slots)) and min(slots) > 0 and max(slots) < len(state),
            'ALIAS_PRIVATE_SLOTS')
    shape = (max(slots)+1, *state.shape[1:])
    require(shape[0]*shape[1]*shape[2]*state.element_size() <= budget, 'ALIAS_PRIVATE_BUDGET')
    old = take_slots(state, owners)
    scratch = state.new_zeros(shape)
    require(scratch.untyped_storage().data_ptr() != state.untyped_storage().data_ptr(),
            'ALIAS_STILL_SHARED')
    for slot, saved in zip(slots, old):
        scratch[slot].copy_(saved)
    require(equal_bits(take_slots(scratch, owners), old), 'ALIAS_INITIAL_COPY')
    return old, scratch


def confirm_shift(state, scratch, owners, old, inputs):
    """Single-token causal convolution shifts by one. Validate the private writer once."""
    produced = take_slots(scratch, owners)
    expected = torch.cat((old[:, 1:], inputs.unsqueeze(1)), dim=1)
    require(equal_bits(produced, expected), 'ALIAS_WRITER_UNPROVEN')
    require(equal_bits(take_slots(state, owners), old), 'ALIAS_ORIGINAL_DRIFT')
    return produced
