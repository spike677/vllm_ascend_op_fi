"""Read-only attention row witnesses. A sparse block is not a reduction tile."""
import hashlib
import json

from .quant_squeeze_v2 import require, _hash
from .service_qsa_pages import integers
from .service_replay_pages import gbsa_support, read_pages
from .service_index_measure import pages


def digest(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, separators=(',', ':'),
                                    sort_keys=True).encode()).hexdigest()


def select_rows(positions):
    """Only compare real positions. Never fill a missing prefix from a different step."""
    require(positions and positions[0] >= 0 and positions == list(
        range(positions[0], positions[0] + len(positions))), 'TRACE_POSITION')
    wanted = {90, 511, 513, positions[-1]}
    return [i for i, p in enumerate(positions) if p in wanted]


def compressed(ids, *, ratio, count, residual, rows, index):
    """arch22 CSA with C=2, one sparse KV head, absolute compression coordinates."""
    require(ratio == 2 and type(count) is int and count >= 0 and residual in (0, 1)
            and 0 <= index < rows and count*ratio + residual >= rows, 'TRACE_CSA_LENGTH')
    causal = (count*ratio + residual - rows + index + 1)//ratio
    bound = min(count, len(ids), causal)
    prefix = ids[:bound]
    n = next((i for i, value in enumerate(prefix) if value < 0), bound)
    require(all(i < 0 for i in prefix[n:]), 'TRACE_CSA_HOLE')
    used = prefix[:n]
    require(all(0 <= i < causal for i in used), 'TRACE_CSA_RANGE')
    return used, causal, bound


def base_record(kind, q, out, row, pos, kw):
    require(q.ndim == 3 and out.shape == q.shape and out.dtype == q.dtype
            and kw['layout_q'] == 'TND' and kw['layout_kv'] == 'PA_BBND',
            'TRACE_OPERANDS')
    return dict(path=kind, local=row, position=pos, q_shape=list(q.shape),
                dtype=str(q.dtype), scale=kw['softmax_scale'],
                query=_hash(q[row]), raw=_hash(out[row]),
                metadata_shape=list(kw['metadata'].shape) if kw.get('metadata') is not None else None,
                actual_tiling_key=None, actual_partition=None)


def qsa_record(q, k, v, indices, counts, blocks, kw, out, row, pos, expected):
    seq, order, source = gbsa_support(indices, counts, blocks, kw, row, pos)
    require(seq == 0 and len(kw['block_table']) == 1, 'TRACE_QSA_SEQUENCE')
    keys, values, used = read_pages((k, v), kw['block_table'], seq, order, expected=expected)
    return dict(base_record(source, q, out, row, pos, kw),
                blocks=list(blocks), mode=kw['mask_mode'], residual=kw['residual_block_mode'],
                sparse_shape=list(indices.shape), page_size=k.size(1), pages=used,
                keys=len(order), key_order=digest(order), k=_hash(keys), v=_hash(values),
                sink=None, direct=kw.get('out') is not None)


def mla_record(q, kw, out, row, pos, *, replay):
    ratio = kw['cmp_ratio']
    require(ratio in (0, 2) and kw['ori_sparse_indices'] is None
            and kw['ori_topk_length'] is None and kw['ori_mask_mode'] == 4
            and kw['ori_win_left'] >= 0 and kw['ori_win_right'] == 0
            and integers(kw['cu_seqlens_q']) == [0, len(q)]
            and len(kw['ori_block_table']) == 1, 'TRACE_SWA_BAND')
    cache = kw['ori_kv']
    end = int(kw['seqused_ori_kv'][0]) - len(q) + row
    offset = pos - end
    require(end >= 0 and offset >= 0 and (replay or offset == 0), 'TRACE_ORI_REBASE')
    order = list(range(max(0, end-kw['ori_win_left']), end+1))
    require(order[0]+offset == max(0, pos-kw['ori_win_left']), 'TRACE_SWA_TRUNCATED')
    table = integers(kw['ori_block_table'][0])
    # Replay constructs a private gathered tensor, where block zero can be real.
    k, _, used = read_pages((cache, cache), kw['ori_block_table'], 0, order,
                            expected=table, allow_zero=replay)
    result = dict(base_record('csa' if ratio else 'swa', q, out, row, pos, kw),
                  keys=len(order), key_order=digest([i+offset for i in order]),
                  mode=kw['ori_mask_mode'], left=kw['ori_win_left'], replay=replay,
                  offset=offset, page_size=cache.size(1), pages=used, joint=_hash(k),
                  sink=_hash(kw['sinks']), ratio=ratio)
    if not ratio:
        require(kw['cmp_kv'] is None and kw['cmp_sparse_indices'] is None, 'TRACE_SWA_ONLY')
        return result
    selected = kw['cmp_sparse_indices']
    require(selected is not None and selected.shape[:2] == (len(q), 1)
            and kw['cmp_mask_mode'] == 3 and kw['topk_value_mode'] == 1
            and len(kw['cmp_block_table']) == 1, 'TRACE_CSA_INDICES')
    count = int(kw['seqused_cmp_kv'][0])
    residual = int(kw['cmp_residual_kv'][0])
    ids, causal, bound = compressed(integers(selected[row, 0]), ratio=ratio,
                                    count=count, residual=residual, rows=len(q), index=row)
    require(causal == (pos+1)//ratio, 'TRACE_CSA_COORDINATES')
    # Read each distinct slot once, and keep the original order and multiplicities.
    distinct = list(dict.fromkeys(ids))
    slots, values = pages(kw['cmp_kv'], integers(kw['cmp_block_table'][0]), distinct) if ids else ([], None)
    result.update(cmp_order=digest(ids), cmp_keys=len(ids), cmp_unique=len(distinct),
                  cmp_causal=causal, cmp_bound=bound, cmp_slot_digest=digest(slots),
                  cmp_residual=residual, cmp_joint=values, cmp_shape=list(selected.shape),
                  cmp_page_size=kw['cmp_kv'].size(1))
    return result
