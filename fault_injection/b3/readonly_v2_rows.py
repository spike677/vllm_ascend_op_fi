"""Read CPU batch facts from reviewed V2 boundaries, never infer padded rows."""
import inspect
from collections import namedtuple
from dataclasses import dataclass, replace
import types
import numpy as np
from .model_profile import stored

_TUPLE_GETTER = type(namedtuple("_ReadonlyField", "value").value)


def field(obj, name):
    # InputBatch/ExecuteModelState use dataclass slots. Read native member
    # descriptors only: no properties, custom descriptors or arbitrary getters.
    descriptor = inspect.getattr_static(obj, name, None)
    if type(descriptor) is types.MemberDescriptorType:
        try:
            return descriptor.__get__(obj, type(obj))
        except AttributeError:
            return None
    # ExecuteModelState is a NamedTuple in the installed Qwen4 image.
    # Native tuple getters only; never invoke arbitrary descriptors/properties.
    if isinstance(obj, tuple) and type(descriptor) is _TUPLE_GETTER:
        return descriptor.__get__(obj, type(obj))
    return stored(obj, name)


def is_v2(runner):
    return type(runner).__module__ == 'vllm_ascend.worker.v2.model_runner'


def unknown(reason='V2_BATCH_NOT_PREPARED'):
    return dict(status='UNKNOWN', request_ids=None, request_to_row=None,
                reason=reason, scope='V2 CPU batch metadata; no operator/padding ownership claim')


def _integers(value, size):
    if (type(value) is not np.ndarray or value.ndim != 1
            or value.dtype.kind not in 'iu' or len(value) != size):
        return None
    return [int(x) for x in value]


def request_rows(runner, batch):
    ids = field(batch, 'req_ids')
    n = field(batch, 'num_reqs')
    slots = _integers(field(batch, 'idx_mapping_np'), n) if type(n) is int else None
    inverse = field(field(runner, 'req_states'), 'req_id_to_index')
    if not (type(ids) is list and type(n) is int and 0 < n <= 8192 and len(ids) == n
            and all(type(x) is str and x for x in ids) and len(set(ids)) == n
            and slots is not None and len(set(slots)) == n and min(slots) >= 0
            and type(inverse) is dict
            and all(type(inverse.get(rid)) is int and inverse[rid] == slot
                    for rid, slot in zip(ids, slots))):
        return unknown('V2_REQUEST_STATE_SLOT_JOIN_UNPROVEN')
    counts = _integers(field(batch, 'num_scheduled_tokens'), n)
    starts = _integers(field(batch, 'query_start_loc_np'), n + 1)
    total = field(batch, 'num_tokens')
    draft = field(batch, 'num_draft_tokens')
    token_rows = (counts is not None and starts is not None and type(total) is int
                  and type(draft) is int and draft == 0 and starts[0] == 0
                  and starts[-1] == total and all(x > 0 for x in counts)
                  and all(starts[i + 1] - starts[i] == counts[i] for i in range(n)))
    return dict(status='OBSERVED', request_ids=list(ids),
                request_to_row={rid: i for i, rid in enumerate(ids)},
                request_to_state_slot=dict(zip(ids, slots)),
                token_row_status='OBSERVED' if token_rows else 'UNKNOWN',
                token_row_ranges=({rid: [starts[i], starts[i + 1]] for i, rid in enumerate(ids)}
                                  if token_rows else None),
                reason=None if token_rows else 'V2_TOKEN_RANGES_UNPROVEN',
                scope='prepared V2 batch/state slots and non-draft token ranges; excludes padding and MoE reshuffling')


def forward_ranges(runner, batch, rows):
    """Observe resident CPU axes only. Query rows include rejected candidates."""
    def missing(reason):
        return dict(status='UNKNOWN', reason=reason)

    if type(rows) is not dict or rows.get('status') != 'OBSERVED':
        return missing('V2_REQUEST_JOIN')
    # A reverse slot map can remain self-consistent after batch reordering.
    # Join the supplied observation to the actual prepared axes, including
    # the runner's current forward map, before computing any ranges.
    current = request_rows(runner, batch)
    if current != rows:
        return missing('V2_PREPARED_AXIS_CHANGED')
    ids = rows['request_ids']
    n = len(ids)
    reverse = field(field(runner, 'req_states'), 'index_to_req_id')
    slots = rows['request_to_state_slot']
    if type(reverse) is not dict or any(reverse.get(slots[key]) != key for key in ids):
        return missing('V2_SLOT_OWNER')
    scheduled = _integers(field(batch, 'num_scheduled_tokens'), n)
    offsets = _integers(field(batch, 'cu_num_logits_np'), n + 1)
    # The cumulative query axis may have a padded suffix, including synthetic rows.
    axis = field(batch, 'query_start_loc_np')
    starts = (_integers(axis[:n + 1], n + 1)
              if type(axis) is np.ndarray and axis.ndim == 1 else None)
    total = field(batch, 'num_tokens')
    padded = field(batch, 'num_tokens_after_padding')
    drafts = field(batch, 'num_draft_tokens')
    if not (scheduled and offsets and starts and offsets[0] == starts[0] == 0
            and all(type(k) is int for k in (total, padded, drafts))
            and 0 < total == starts[n] <= padded and drafts >= 0
            and offsets[n] == n + drafts):
        return missing('V2_FORWARD_EXTENT')
    ranges = []
    for i, key in enumerate(ids):
        count = scheduled[i]
        width = offsets[i + 1] - offsets[i]
        if not 0 < width <= count or starts[i + 1] - starts[i] != count:
            return missing('V2_COMPACT_OR_NONLINEAR_AXIS')
        ranges.append(dict(request_index=i, slot=slots[key],
                           forward=[starts[i], starts[i + 1]],
                           logits=[offsets[i], offsets[i + 1]]))
    return dict(status='PARTIAL', ranges=ranges, valid=total, physical=padded,
                reason='V2_CPU_AXES_ONLY', draft_count=drafts)


@dataclass(frozen=True)
class RequestAttempt:
    """Worker-local correlation, independent of the current order in a batch."""

    boot: str
    generation: int
    engine: int
    rank: int
    role: str
    producer: str
    request: str
    lifetime: int
    residence: int
    slot: int
    sequence: int

    def __post_init__(self):
        if (self.role not in ('target', 'assistant')
                or not all(type(s) is str and s for s in (self.boot, self.producer, self.request))
                or not all(type(i) is int and i >= 0 for i in (
                    self.generation, self.engine, self.rank, self.lifetime,
                    self.residence, self.slot, self.sequence))):
            raise ValueError('V2_ATTEMPT_IDENTITY')

    def previous_position(self, result, now, position, *, recompute):
        """Use only an untrimmed, settled forward from this residency and producer."""
        if (self.role != 'target' or type(now) is not RequestAttempt or recompute is not False
                or type(position) is not int or position <= 0 or type(result) is not dict
                or result.get('attempt') != self or result.get('status') != 'OBSERVED'
                or any(type(result.get(k)) is not int for k in (
                    'computed_end', 'last_input', 'runner_end', 'scheduled_end', 'final_end'))
                or result['computed_end'] != position or result['last_input'] != position - 1
                or not (result['runner_end'] == result['scheduled_end'] == result['final_end'] == position + 1)
                or now.sequence != self.sequence + 1
                or replace(now, sequence=self.sequence) != self):
            return None
        return position - 1


def settle_forward(anchor, drafts, returned, rejected, scheduled, final, computed_end, *, attempt):
    """Join a linear validation attempt to its actual scheduler and final prefixes.

    Inputs are already grouped by one request attempt. No token IDs are retained.
    The retained input position is distinct from the last output position.
    """
    sequences = (drafts, returned, scheduled, final)
    if type(attempt) is not RequestAttempt or attempt.role != 'target':
        return dict(status='UNKNOWN', reason='V2_TARGET_ATTEMPT')
    if any(type(v) not in (tuple, list) or any(type(t) is not int or t < 0 for t in v)
           for v in sequences) or any(type(v) is not int or v < 0
                                      for v in (anchor, rejected, computed_end)):
        return dict(status='UNKNOWN', reason='V2_ATTEMPT_FIELDS')
    n = len(returned)
    if (not n or n + rejected != len(drafts) + 1
            or tuple(returned[:-1]) != tuple(drafts[:n - 1])
            or tuple(scheduled) != tuple(returned[:len(scheduled)])
            or tuple(final) != tuple(scheduled[:len(final)])
            or computed_end != anchor + n):
        return dict(status='UNKNOWN', reason='V2_PREFIX_NOT_PROVEN')
    complete = len(final) == n
    return dict(attempt=attempt, status='OBSERVED' if complete else 'PARTIAL',
                accepted=n - 1, computed_end=computed_end, runner_end=anchor + 1 + n,
                scheduled_end=anchor + 1 + len(scheduled), final_end=anchor + 1 + len(final),
                last_kind=('ordinary' if not drafts else 'correction' if rejected else 'bonus'),
                last_input=computed_end - 1 if complete else None)
