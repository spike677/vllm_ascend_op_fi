"""Read CPU batch facts from reviewed V2 boundaries, never infer padded rows."""
import inspect
from collections import namedtuple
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
