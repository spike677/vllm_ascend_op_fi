"""TP-wide decisions for the Python paged-attention boundary.

Equal hashes take the fast path. Compare unequal BF16 replicas in bounded
chunks. Local rollback is always bit-exact. No tensor data in receipts.
"""
from hashlib import sha256

import torch

from ..service_projection import require


def exchange(tp, packet):
    if len(tp) == 1:
        return [packet]
    from vllm.distributed.parallel_state import get_tp_group
    group = get_tp_group()
    # An invalid local observation must participate as well. Do not throw a
    # local validation error between peers entering the same collective.
    if tuple(group.ranks) != tuple(tp):
        packet = dict(packet, error='PAGED_GROUP')
    records = [None] * len(group.ranks)
    torch.distributed.all_gather_object(records, packet, group=group.cpu_group)
    return records


def row_bytes(rows):
    return b''.join(t.detach().to('cpu').contiguous().view(torch.uint8).numpy().tobytes()
                    for t in rows)


def _ordered(t):
    signed = t.view(torch.int16).int()
    return torch.where(signed < 0, -32768 - signed, signed)


def _bf16(raw):
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)


def checked_bytes(rows):
    raw = row_bytes(rows)
    require(all(r.dtype == torch.bfloat16 for r in rows) and raw and
            bool(torch.isfinite(_bf16(raw)).all()), 'PAGED_FINITE')
    return raw


def distance(x, y, dim=1, *, steps=16):
    """Symmetric relative error. The zero neighbourhood is per head, never global."""
    require(len(x) == len(y) > 0 and dim > 0 and not len(x) % (2*dim), 'PAGED_REPLICA_SHAPE')
    a, b = [_bf16(z).reshape(-1,dim) for z in (x,y)]
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return dict(max_abs=None, max_rel=None, max_ulp=None, nonfinite=True, close=False)
    delta = (a.double()-b.double()).abs()
    scale = torch.maximum(a.double().abs(), b.double().abs())
    rel = delta / scale.clamp_min(torch.finfo(torch.float64).tiny)
    ulp = (_ordered(a)-_ordered(b)).abs()
    # BF16: 16 representable steps. Near zero one cancellation can cross
    # the sign bit. Limit that exception to 1/512 of this head's amplitude.
    close = (ulp <= steps) | (delta <= scale.amax(-1,keepdim=True)/512)
    return dict(max_abs=float(delta.max()), max_rel=float(rel.max()),
                max_ulp=int(ulp.max()), close=bool(close.all()))


def distinct(rows):
    # Same-rank token separation, not the cross-rank accumulation budget.
    for t in rows:
        a,b,c = (row_bytes((r,)) for r in t)
        if any(distance(x,y,t.shape[-1],steps=4)['close'] for x,y in ((a,b),(a,c),(b,c))):
            return False
    return True


def _quantized(original, written, dim):
    # #14 is discontinuous at half-steps. Two accepted source heads may
    # straddle a threshold. Audit each written K against its own source
    # instead of granting an enlarged tolerance to arbitrary output bytes.
    half = len(original)//2
    if written[half:] != original[half:]:
        return False
    row = _bf16(original[:half]).reshape(-1,dim).float()
    step = row.abs().amax(-1,keepdim=True).clamp_min(1e-30)/112
    ref = ((row/step).round().clamp(-7,7)*step).bfloat16()
    return torch.equal(ref, _bf16(written[:half]).reshape_as(ref))


def compare(tp, pairs, payload, size, dim=1, original=None):
    result = dict(max_abs=0., max_rel=0., max_ulp=0, close=True)
    width = (128*1024//(2*dim))*(2*dim)
    require(width and size % (2*dim) == 0, 'PAGED_REPLICA_SHAPE')
    for offset in range(0, size, width):
        records = exchange(tp, dict(chunk=payload[offset:offset+width]))
        for i, j in pairs:
            dif = distance(records[i]['chunk'], records[j]['chunk'], dim)
            if dif.get('nonfinite'):
                return dif
            result['close'] &= dif['close']
            for key in ('max_abs','max_rel','max_ulp'):
                result[key] = max(result[key], dif[key])
    if original is not None and not result['close']:
        # Only one K and V head per member when replicated.
        try:
            exact = _quantized(original,payload,dim)
        except Exception:
            exact = False
        result['quantization_checked'] = True
        result['close'] = all(r['exact'] for r in exchange(tp,dict(exact=exact)))
    return result


def decide(tp, stage, local, payload=b'', *, original=None):
    """All participants choose the same sequence of collectives."""
    packet = dict(local, stage=stage, nbytes=len(payload),
                  sha256=sha256(payload).hexdigest() if payload else None)
    records = exchange(tp, packet)
    summary = dict(stage=stage, members=records, max_abs=None, max_rel=None, max_ulp=None)
    errors = [r for r in records if r.get('error')]
    if errors:
        errors.sort(key=lambda r: r['error'] != 'PAGED_RESTORE')
        summary['first_rank'] = errors[0]['rank']
        return errors[0]['error'], summary
    if ([r['rank'] for r in records] != list(tp)
            or any(r['stage'] != stage for r in records)):
        return 'PAGED_GROUP', summary
    if any(r['identity'] != records[0]['identity'] for r in records):
        return 'PAGED_TP_STEP', summary
    states = {r['state'] for r in records}
    if states == {'skip'} or (stage in ('write','restore') and 'skip' in states):
        return 'skip', summary
    if states != {'ready'}:
        return 'PAGED_TP_ELIGIBILITY', summary
    width = len(records[0]['replicas'])
    if not width or len(tp) % width or any(
            r['replicas'] != list(range(i//width*width,(i//width+1)*width))
            for i,r in enumerate(records)):
        return 'PAGED_GROUP', summary
    if len({(r['nbytes'],r.get('shapes')) for r in records}) != 1:
        return 'PAGED_REPLICA_SHAPE', summary
    pairs = [(i,j) for i,r in enumerate(records) for j in r['replicas']
             if i < j and r['sha256'] != records[j]['sha256']]
    if pairs and stage != 'restore':
        summary['different_ranks'] = [(tp[i],tp[j]) for i,j in pairs]
        dim = records[0]['shapes'][0][-1]
        summary.update(compare(tp,pairs,payload,records[0]['nbytes'],dim,original))
        if not summary['close']:
            return 'PAGED_REPLICA_BYTES', summary
    elif width > 1 and payload and stage != 'restore':
        summary.update(max_abs=0.,max_rel=0.,max_ulp=0)
    if stage == 'prepare' and any(not r.get('distinct',True) for r in records):
        return 'skip', summary
    return None, summary


def reason(exc):
    text = str(exc)
    return text if text.startswith('PAGED_') and text.isidentifier() else 'PAGED_CHECK_'+type(exc).__name__


def snapshot(a, meta, diag, tokens=1):
    """Snapshot exactly the group consumed by this layer, before any mutation."""
    for name, cache in (('k',a.key_cache),('v',a.value_cache)):
        diag[name] = dict(shape=list(cache.shape),strides=list(cache.stride()),dtype=str(cache.dtype))
    bnsd = bool(getattr(a,'use_bnsd_kv_cache',False))
    k = a.key_cache
    diag.update(bnsd=bnsd,blocks=len(k),block_size=k.shape[2 if bnsd else 1])
    table = meta.block_tables
    diag['block_tables'] = dict(dtype=str(table.dtype),width=len(table[0]),
                                first8=table[0,:8].detach().cpu().tolist())
    # Blocking D2H of this layer's slot and table occurs on the writer's
    # current stream. FIA consumes a frozen list, PA consumes seq_lens.
    diag['slot'] = int(meta.slot_mapping[:1].detach().cpu().tolist()[0])
    diag['slot_mapping'] = [diag['slot']]
    lengths = diag['lengths'] = {}
    for key in ('seq_lens','seq_lens_list','seq_lens_gpu','seq_lens_cpu'):
        value = getattr(meta,key,None)
        if value is not None and len(value):
            lengths[key] = int(value[0])
    diag['seq_lens'] = [lengths.get('seq_lens')]
    pa = False
    if a.sliding_window is None and hasattr(a,'vllm_config'):
        from vllm_ascend.attention.utils import using_paged_attention
        pa = using_paged_attention(tokens,a.vllm_config,a.head_size)
    source = 'seq_lens' if pa else 'seq_lens_list'
    require(source in lengths, 'PAGED_READER_LENGTH')
    diag['length_source'] = source
    diag['seq_len'] = lengths[source]
    diag['mirror_drift'] = [k for k,v in lengths.items() if v != lengths[source]]
