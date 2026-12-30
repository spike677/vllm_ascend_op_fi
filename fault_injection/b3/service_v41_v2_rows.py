"""Read-only MRV2 replay observations for the V4.1 projection adapters.

The caller supplies the actual input batch and forward context of a step,
after framework metadata synchronization. No hooks, new collectives, cache
mutations, or trial permissions. A row map is not proof of an operator read.
"""
from dataclasses import dataclass, replace
from itertools import accumulate
import sys

import torch

from .quant import same
from .quant_squeeze import Span
from .service_projection_events import require


# Archived 0.34 reference measurements. Verify the live objects independently.
SOURCES = {
    "vllm_ascend.worker.v2.model_runner": "d19e22ad00e55a8769d2837c9be8e7ec668b4dce35e552d21b0c767213dbf066",
    "vllm.forward_context": "13e92a5b8ea8291d2e0de33d052b2a69c47d37d0c2ebf58d8fd2fb8b93ecd15b",
    "vllm_ascend.models.deepseek_v41.model": "03ccbeee48d0f7e9f4e6b5668d0d1d0588b568c2e70be851677f5f6140f67ee3",
    "vllm_ascend.models.deepseek_v41.engram.model_state": "e1a7e457aae9a62daa475ce20dd6eda3a19be9ac38ef12a1324aeb31e25cd2b8",
    "vllm_ascend.models.deepseek_v41.decoder_replay_state": "c1404b8e65bea22eccd925d96ce2184ffbd2f193357b5128cc9db1187f3c2928",
    "vllm_ascend.models.deepseek_v41.decoder_replay_layers": "bb578ecf22288e2e96a47f5459905edc6f211211d36c596f345ec1ef2e15af0f",
    "vllm_ascend.worker.v2.input_batch": "045c8ee4a6e07a8fea5afd8bbc5618df7227b6787986daa44614e17baea8e11c",
    "vllm.v1.worker.gpu.input_batch": "de4115b7e9e169ff920acccf20a137582321ed696e9802aa7b48f074cd6aac4b",
    "vllm_ascend.ops.triton.decoder_replay": "040a8af0994e2583784b835eb47f38bd8fe3cbeb60e896697b4638b49b7338cc"
}


@dataclass(frozen=True)
class Axis:
    """Physical output slots, original step-local input rows and logical positions."""

    spans: tuple[Span, ...]
    source_rows: tuple[int, ...]
    positions: tuple[int, ...]
    capacity: int
    execution: tuple[int, ...]
    floor: tuple[int, ...] | None

    def valid(self):
        return sum(s.stop - s.start for s in self.spans)


@dataclass(frozen=True)
class Step:
    cut: int
    start: int
    end: int
    original: Axis
    replay: Axis
    first_swa: Axis | None
    mode: str

    def axis(self, layer, *, full_kv=False):
        """Expected input to this role. The caller must still witness the read."""
        require(type(layer) is int and 0 <= layer < self.end, 'V2_LAYER')
        if full_kv:
            require(self.first_swa is not None and layer == self.cut, 'V2_FULL_WRITER')
            return self.original
        if layer < self.start:
            return self.original
        if self.first_swa is not None and layer == self.cut:
            return self.first_swa
        return self.replay


def _ints(tensor, count, reason):
    require(isinstance(tensor, torch.Tensor) and tensor.ndim == 1
            and tensor.dtype in (torch.int32, torch.int64) and tensor.numel() >= count, reason)
    return tuple(tensor[:count].detach().cpu().tolist())


def _vector(values, count, kind, reason):
    data = tuple(values[:count].tolist())
    require(len(data) == count and all(type(v) is kind for v in data), reason)
    return data


def _spans(ids, widths, mask):
    """Exclude both final padding and real holes. Do not invent adjacency."""
    result = []
    cursor = 0
    for request, width in zip(ids, widths, strict=True):
        end = cursor + width
        while cursor < end:
            if mask[cursor]:
                cursor += 1
                continue
            first = cursor
            while cursor < end and not mask[cursor]:
                cursor += 1
            result.append(Span(request, first, cursor))
    return tuple(result)


def _mask(mask, length):
    require(isinstance(mask, torch.Tensor) and mask.dtype == torch.bool
            and mask.ndim == 1 and mask.numel() >= length, 'V2_MASK')
    return tuple(mask[:length].detach().cpu().tolist())


def _lengths(vector, local, replicas, width):
    require(type(local) is int and 0 <= local < replicas and type(width) is int
            and width > 0, 'V2_DP_LOCAL')
    if replicas == 1 and vector is None:
        return (width,)
    values = _ints(vector, replicas, 'V2_DP_EXECUTION')
    require(vector.numel() == replicas and values[local] == width
            and all(n >= 0 for n in values), 'V2_DP_EXECUTION')
    return values


def _inputs(batch, state, execution):
    n = batch.num_reqs
    require(type(n) is int and n > 0 and type(batch.is_dummy) is bool, 'V2_REQUEST_COUNT')
    keys = tuple(batch.req_ids[:n])
    require(len(keys) == len(set(keys)) == n and all(type(k) is str and k for k in keys), 'V2_ID')
    starts = _vector(batch.query_start_loc_np, n+1, int, 'V2_OFFSETS')
    require(starts == _ints(batch.query_start_loc, n+1, 'V2_OFFSETS')
            and starts[0] == 0 and starts[-1] == batch.num_tokens
            and 0 < starts[-1] <= batch.num_tokens_after_padding, 'V2_OFFSETS')
    widths = tuple(b-a for a,b in zip(starts, starts[1:]))
    positions = _ints(batch.positions, starts[-1], 'V2_POSITIONS')
    require(all(w > 0 for w in widths), 'V2_OFFSETS')
    mask = _mask(batch.is_padding, batch.num_tokens_after_padding)
    require(all(mask[starts[-1]:]), 'V2_PAD_TAIL')
    spans = () if batch.is_dummy else _spans(keys, widths, mask)
    base = Axis(spans, tuple(range(starts[-1])), positions, batch.num_tokens_after_padding, execution, None)
    if batch.is_dummy:
        return base, keys, starts, widths, widths, mask, ()
    slots = _vector(batch.idx_mapping_np, n, int, 'V2_REQUEST_SLOT')
    require(len(set(slots)) == n and min(slots) >= 0 and max(slots) < len(state.keeps_rows)
            and slots == _ints(batch.idx_mapping, n, 'V2_REQUEST_SLOT'), 'V2_REQUEST_SLOT')
    pre = _vector(batch.is_prefilling_np, n, bool, 'V2_PREFILL')
    preserve = _vector(state.keeps_rows[list(slots)], n, bool, 'V2_RETAIN')
    kept = tuple(min(size, state.layers.window) if pre[i] and not preserve[i] else size
                 for i, size in enumerate(widths))
    return base, keys, starts, widths, kept, mask, slots


def _gather(state, original, keys, offsets, kept, mask, execution):
    actual = sum(kept)
    lengths = tuple(accumulate(kept, initial=0))
    dropped = tuple(a-b for a,b in zip(offsets, lengths, strict=True))
    require(actual == state.num_actual_tokens == state.layers.num_actual_rows
            and actual == state.num_tokens and state.layers.num_padded_rows is None
            and same(state.layers.rows, state.rows[:actual]), 'V2_REPLAY_BUFFER')
    require(_ints(state.offsets, len(lengths), 'V2_REPLAY_LENGTHS') == lengths
            and _vector(state.dropped_before.np, len(dropped), int, 'V2_DROP') == dropped
            and _ints(state.dropped_before.gpu, len(dropped), 'V2_DROP') == dropped,
            'V2_REPLAY_LENGTHS')
    rows = tuple(i for n,end in zip(kept, offsets[1:], strict=True) for i in range(end-n,end))
    positions = tuple(original.positions[i] for i in rows)
    padding = tuple(mask[i] for i in rows)
    require(_ints(state.layers.rows, actual, 'V2_GATHER') == rows
            and _ints(state.positions, actual, 'V2_POSITION') == positions
            and _mask(state.padding, actual) == padding, 'V2_SOURCE')
    return Axis(_spans(keys, kept, padding), rows, positions, actual, execution, None)


def _floors(owner, batch, slots, lengths):
    n = len(slots)
    pre = _vector(batch.is_prefilling_np, n, bool, 'V2_PREFILL')
    source = tuple(int(owner._replay_start_np[s]) if p else 0
                   for s,p in zip(slots, pre, strict=True))
    require(source == _ints(owner._replay_start.gpu, n, 'V2_ENCODER_FLOOR')
            and min(source) >= 0, 'V2_ENCODER_FLOOR')
    state = owner.decoder_replay_state
    sequence = _ints(batch.seq_lens, n, 'V2_LENGTHS')
    starts = _ints(batch.query_start_loc, n+1, 'V2_OFFSETS')
    floor = []
    for i, kept in enumerate(lengths):
        count = starts[i+1] - starts[i]
        history = 0 if count > kept else state.layers.window - 1
        require(sequence[i] >= kept and source[i] <= sequence[i], 'V2_SEQUENCE_LENGTH')
        floor.append(max(source[i], sequence[i] - kept - history))
    require(tuple(floor) == _ints(state.replay_start, n, 'V2_FLOOR'), 'V2_REPLAY_FLOOR')
    return source, tuple(floor)


def _stack(owner, body, state):
    from .service_qsa_input import observe_modules
    require(all(sys.modules.get(name) is not None for name in SOURCES), 'V2_SOURCE_MISSING')
    audit = observe_modules(SOURCES)
    base = 'vllm_ascend.models.deepseek_v41.'
    require(type(body) is sys.modules[base+'model'].DeepseekV41Model
            and type(owner) is sys.modules[base+'engram.model_state'].EngramModelState
            and type(state) is sys.modules[base+'decoder_replay_state'].DecoderReplayState
            and type(state.layers) is sys.modules[base+'decoder_replay_layers'].AscendDecoderReplayLayers
            and sys.modules[base+'decoder_replay_state'].gather_replay_batch
            is sys.modules['vllm_ascend.ops.triton.decoder_replay'].gather_replay_batch,
            'V2_STACK')
    from .bindings.interfaces import EDGES, review
    review(state._prepare_compact_replay, EDGES['DecoderReplayState._prepare_compact_replay'])
    review(state._gather, EDGES['DecoderReplayState._gather'])
    review(state.layers.__call__, EDGES['AscendDecoderReplayLayers.__call__'])
    review(sys.modules[base+'decoder_replay_state'].gather_replay_batch, EDGES['gather_replay_batch'])
    return audit


class V2ReplayRows:
    """Bind once. Read at the replay consumer, inside that step's context."""

    def __init__(self, owner, body):
        state = getattr(owner, 'decoder_replay_state', None)
        require(state is not None and owner.decoder_replay is None, 'V2_REPLAY_STATE')
        self.upstream = _stack(owner, body, state)
        self.owner, self.body, self.state = owner, body, state
        self.layers = state.layers
        self.model = owner.model
        self.end = body.end_layer
        self.cut = max(body.config.kv_source_layer_ids)
        self.start = body.decoder_replay_start
        self.window = body.config.sliding_window
        self.replicas = state.config.parallel_config.data_parallel_size
        self._check()

    def _check(self):
        owner, body, state, layers = self.owner, self.body, self.state, self.layers
        p = state.config.parallel_config
        require(owner.model is self.model and self.model.decoder_replay_layers is layers
                and owner.decoder_replay_state is state and owner.decoder_replay is None
                and body.decoder_replay_layers is state.layers is layers
                and layers.run_layers == body._run_replay_layers
                and body.start_layer == 0 and body.end_layer == self.end
                and 0 <= self.cut == max(body.config.kv_source_layer_ids) < self.end
                and self.start == body.decoder_replay_start < self.end
                and 0 < self.window == body.config.sliding_window == layers.window,
                'V2_REPLACED')
        require(p.prefill_context_parallel_size == p.decode_context_parallel_size
                == p.pipeline_parallel_size == 1 and not p.use_ubatching
                and p.data_parallel_size == self.replicas and type(self.replicas) is int and self.replicas > 0
                and not body.use_sequence_parallel and not layers.sequence_parallel
                and layers.num_padded_rows is None, 'V2_LAYOUT')
        if self.start == self.cut:
            layer = body.layers[self.cut]
            require(layers.write_batch_kv == layer.write_kv and layers.first_swa_prefix
                    and layers.first_swa_prefix == layer.self_attn.v41_impl.swa_prefix
                    and self.cut not in body.config.engram_layer_ids, 'V2_CUT')
        else:
            require(self.start == self.cut + 1 and layers.write_batch_kv is None
                    and layers.first_swa_prefix is None, 'V2_NEXT')


    def observe(self, batch, *, dp_index, original_execution, context):
        """Use the original DP lengths and the new ones separately.

        Check offsets and gather outputs from the actual step. Never infer the
        number of business tokens from either DP execution vector.
        """
        self._check()
        owner, state, layers = self.owner, self.state, self.layers
        original_exec = _lengths(original_execution, dp_index, self.replicas,
                                 batch.num_tokens_after_padding)
        original, ids, offsets, widths, kept, mask, slots = _inputs(batch, state, original_exec)
        mode = 'original'
        replay = original
        first = None
        if layers.context_factory is None:
            require(layers.rows is None, 'V2_STALE_ROWS')
        else:
            require(layers.context_factory == state.forward_context and state.replay_pcp_context is None
                    and state.metadata_ready is None, 'V2_CONTEXT')
            execution = _lengths(state.dp_tokens, dp_index, self.replicas, state.num_tokens)
            if layers.rows is None:
                # The remote engine compressed. Local offsets and valid bits
                # remain the original ones, including all-dummy local work.
                require(self.replicas > 1 and kept == widths and state.num_tokens == original.capacity
                        and state.num_actual_tokens == (0 if batch.is_dummy else offsets[-1]),
                        'V2_PEER_REPLAY')
                mode = 'peer_only'
                replay = replace(original, execution=execution)
            else:
                require(not batch.is_dummy and kept != widths
                        and context.attn_metadata is state.metadata, 'V2_LOCAL_REPLAY')
                replay = _gather(state, original, ids, offsets, kept, mask, execution)
                source, derived = _floors(owner, batch, slots, kept)
                require(state.first_swa_builder is None or layers.first_swa_prefix,
                        'V2_SWA_METADATA')
                if layers.first_swa_prefix is not None:
                    require(state.first_swa_builder is not None
                            and layers.first_swa_prefix in state.first_swa_builder[1]
                            and layers.first_swa_prefix in state.metadata, 'V2_FIRST_SWA')
                    first = replace(replay, floor=source)
                replay = replace(replay, floor=derived)
                mode = 'local'
        if self.replicas > 1:
            dp = getattr(context, 'dp_metadata', None)
            require(dp is not None and _lengths(dp.num_tokens_across_dp_cpu, dp_index,
                    self.replicas, replay.capacity) == replay.execution, 'V2_DP_CONTEXT')
        expected = [True] * replay.capacity
        for span in replay.spans:
            expected[span.start:span.stop] = [False] * (span.stop - span.start)
        mask = _mask(context.is_padding, replay.capacity)
        require(tuple(expected) == mask or (batch.is_dummy and not replay.spans),
                'V2_CONTEXT_ROWS')
        return Step(self.cut, self.start, self.end, original, replay, first, mode)
