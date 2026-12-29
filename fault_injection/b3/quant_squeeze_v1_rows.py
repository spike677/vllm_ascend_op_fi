"""V4.1 V1 batch evidence for D032, independent of target selection and arithmetic.

Use immediately after the reviewed _prepare_inputs result and before any
token redistribution. No assumptions about the scheduler dictionary order.
"""
import numpy as np

from .quant_squeeze_join import local_spans


def _vector(storage, count):
    if (type(storage) is not np.ndarray or storage.ndim!=1 or storage.dtype.kind not in 'iu'
            or storage.size<count):
        raise ValueError('D032_V1_CPU_VECTOR')
    return storage[:count]


def v1_schedule(runner, scheduler, counts, prepared):
    """Cross-check only the live prefix of the runner's preallocated CPU arrays."""
    if (runner.use_dcp is not False or runner.dcp_size!=1
            or runner.vllm_config.parallel_config.prefill_context_parallel_size!=1
            or runner.vllm_config.speculative_config is not None
            or scheduler.scheduled_spec_decode_tokens or type(prepared) is not tuple
            or len(prepared)!=3 or prepared[1] is not None):
        raise ValueError('D032_V1_REDISTRIBUTION_OR_DRAFT')
    batch=runner.input_batch
    ids=tuple(batch.req_ids)
    n=batch.num_reqs
    total=scheduler.total_num_scheduled_tokens
    planned=dict(scheduler.num_scheduled_tokens)
    if (type(n) is not int or n<=0 or len(ids)!=n or n!=len(planned) or len(set(ids))!=n
            or any(type(k) is not str or not k for k in ids)
            or set(ids)!=set(planned) or type(total) is not int or total<=0
            or type(prepared[2]) is not int or prepared[2]!=total
            or batch.req_id_to_index!={rid:i for i,rid in enumerate(ids)}):
        raise ValueError('D032_V1_SCHEDULE')
    if any(type(v) is not int or v<1 for v in planned.values()) or sum(planned.values())!=total:
        raise ValueError('D032_V1_TOKEN_COUNT')
    expected=[planned[k] for k in ids]
    if (_vector(counts,n).tolist()!=expected or len(counts)!=n
            or _vector(runner.num_scheduled_tokens.np,n).tolist()!=expected):
        raise ValueError('D032_V1_COUNTS')
    offsets=_vector(runner.query_start_loc.np,n+1).tolist()
    indices=_vector(runner.req_indices.np,total)
    if (offsets[0]!=0 or offsets[-1]!=total or
            any(end-start!=num or not np.all(indices[start:end]==i)
                for i,(start,end,num) in enumerate(zip(offsets,offsets[1:],expected)))):
        raise ValueError('D032_V1_RANGES')
    observed=dict(request_ids=ids,status='OBSERVED',token_row_status='OBSERVED',
                  token_row_ranges={rid:offsets[i:i+2] for i,rid in enumerate(ids)})
    return observed,planned


def v1_projection_spans(frame, local_rows):
    """A sharded, packed or padded projection needs its own proven local map."""
    observed,planned=frame
    if local_rows!=sum(planned.values()):
        raise ValueError('D032_V1_LOCAL_MAP')
    return local_spans(observed,planned,local_rows)
