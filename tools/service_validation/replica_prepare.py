"""Offline provenance of non-fused MoE prepare, before any selector perturbation.

A scheduler origin is a logical row, not an expert contribution. Index maps
below describe only the prepare→selector edge. Dispatch order comes separately
from the observed expert slots via replica_routes. This never runs a collective.
"""
import torch

from fault_injection.b3.service_moe_call import same
from fault_injection.b3.service_moe_sources import SOURCES
from replica_routes import check, natural, mc2_source_rows, routed


def source_indices(dispatch, tp, local, sp, n, padded):
    """Indices into this rank's original input. None marks newly added padding."""
    check(dispatch in ('AllToAllV', 'MC2') and natural(tp) and tp > 0 and
          natural(local) and local < tp and type(sp) is bool and natural(n), 'SLICE_SCOPE')
    if dispatch == 'AllToAllV':
        # Here tensor_split can return unequal slices. SP has already split input.
        check(padded is None, 'UNEXPECTED_PADDING')
        length = n if sp else max(n, tp)
    else:
        check(natural(padded) and padded % tp == 0, 'MC2_EXTENT')
        length = padded // tp if sp else padded
        check(length >= n, 'MC2_EXTENT')
    start, span = 0, length
    if not sp:
        size, rest = divmod(length, tp)
        start = local * size + min(local, rest)
        span = size + (local < rest)
    return tuple(i if i < n else None for i in range(start, start + span))


def _equal(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and
            torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def _scores(r, ids, experts):
    src, dst = r['gate'], r['prepared']
    check(all(isinstance(t, torch.Tensor) and t.device.type == 'cpu' and t.ndim == 2
              and t.dtype == torch.float32 and t.shape[1] == experts
              and torch.isfinite(t).all().item() for t in (src, dst)), 'SCORE_LAYOUT')
    check(len(src) == len(r['source']) and len(dst) == len(ids), 'SCORE_ROWS')
    check(same(dst, r['selector_input']), 'SELECTOR_INPUT')
    # Pre-sharded AllToAll passes the tensor through. Copies with equal values
    # are not evidence for that direct edge.
    if r['sp'] and len(dst) == len(src):
        check(same(src, dst), 'DIRECT_INPUT')
    valid = [i for i in ids if i is not None]
    check(_equal(dst[:len(valid)], src[valid]) and
          not torch.count_nonzero(dst[len(valid):]).item(), 'PREPARED_SCORES')


def review_prepare(domain, boots, layer, round_id, sources, records):
    """Validate one layer/collective round with independently observed scheduler maps.

    sources[dp] is the whole pre-SP layout, including explicitly unowned rows.
    SP here describes an observed pre-split input. It requires the matching
    prepare argument, independently of the deployment's SP configuration.
    """
    model = domain.profile
    check(model in ('q4', 'v41') and natural(layer) and type(round_id) is str and round_id
          and domain.dispatch in ('MC2', 'AllToAllV'), 'PREPARE_SCOPE')
    experts = {'q4': 256, 'v41': 384}[model]
    digest = SOURCES[model]['vllm_ascend.ops.fused_moe.prepare_finalize']
    check(len(records) == len(domain.ep) and {r['rank'] for r in records} == set(domain.ep)
          == set(boots) and all(type(b) is str and b for b in boots.values())
          and len(set(boots.values())) == len(boots), 'PREPARE_MEMBERS')
    check(type(sources) is tuple and len(sources) == 2 and all(type(s) is tuple for s in sources),
          'SCHEDULER_MAP')
    observed = [o for s in sources for o in s if o is not None]
    check(len(observed) == len(domain.origins) and set(observed) == set(domain.origins)
          and all(o is None or o.engine == i for i, s in enumerate(sources) for o in s),
          'SCHEDULER_MAP')
    output, reference, gates, masks = {}, {}, {}, {}
    uniform = None
    for r in records:
        engine, rank = r['engine'], r['rank']
        check(natural(engine) and engine < 2 and natural(rank) and rank in domain.tp[engine]
              and r['tp'] == domain.tp[engine] and r['ep'] == domain.ep
              and r['boot'] == boots[rank] and r['run'] == domain.run
              and natural(r['step']) and r['step'] == domain.step and r['round'] == round_id
              and natural(r['layer']) and r['layer'] == layer, 'PREPARE_IDENTITY')
        check(r['source_sha'] == digest and r['dispatch'] == r['selected'] == domain.dispatch
              and (model, r['runner']) in (('q4', 'v2'), ('v41', 'v1'))
              and r['profile_run'] is False and r['hash_router'] is False
              and r['pcp'] == 1 and natural(r['pcp']) and r['calls'] == 1 and natural(r['calls']),
              'PREPARE_BRANCH')
        width, local = len(r['tp']), r['tp'].index(rank)
        sp, padded = r['sp'], r['padded']
        check(r.get('replace_allreduce') is sp, 'UNPROVEN_SHARD_TRANSFORM')
        shape = (sp, padded, r.get('global_bs'))
        check(uniform is None or uniform == shape, 'PREPARE_LAYOUT_DRIFT')
        uniform = shape
        src = sources[engine]
        if sp:
            span, rem = divmod(len(src), width)
            check(not rem, 'SP_LAYOUT')
            src = src[span*local:span*(local+1)]
        check(r['source'] == src, 'PREPARE_SOURCE')
        ids = source_indices(r['dispatch'], width, local, sp, len(src), padded)
        check(r['indices'] == ids and all(i is None or natural(i) for i in r['indices']),
              'SLICE_INDICES')
        expected = tuple(None if i is None else src[i] for i in ids)
        check(r['prepared_origins'] == expected, 'SLICE_ORIGIN')
        _scores(r, ids, experts)
        if not sp:
            check(_equal(reference.setdefault(engine, r['gate']), r['gate']), 'TP_REPLICA_SCORES')
        if domain.dispatch == 'MC2':
            m = mc2_source_rows(domain, model=model, runner=r['runner'], prepared=expected,
                                global_bs=r['global_bs'], runner_padding=r['runner_padding'],
                                dispatch_mask=r['dispatch_mask'], combine_mask=r['combine_mask'])
            masks[rank] = m['active_nonbusiness']
        else:
            check(r.get('dispatch_mask') is None and r.get('combine_mask') is None, 'ALLTOALL_MASK')
        for i, o in enumerate(expected):
            if o is not None:
                check(o not in gates, 'DUPLICATE_ORIGIN')
                gates[o] = r['prepared'][i]
        output[rank] = expected
    check(set(gates) == set(domain.origins), 'MISSING_ORIGIN')
    return dict(domain=domain, origins=output, layer=layer, round_id=round_id, boots=dict(boots),
                valid_scores=(torch.stack([gates[o] for o in domain.origins])
                              if gates else torch.empty((0, experts), dtype=torch.float32)),
                active_nonbusiness=masks, dispatch_order_proven=False, consumption_proven=False)


def selection_after_prepare(proof, reports, mapping, shared):
    """Join logical/physical selector rows to the exact prepare step, including holes."""
    d = proof['domain']
    experts, k = {'q4': (256, 8), 'v41': (384, 6)}[d.profile]
    check(len(mapping) == experts, 'EXPERT_WIDTH')
    for r in reports:
        rank = r['rank']
        check(natural(rank) and rank in proof['boots'] and proof['boots'][rank] == r['boot']
              and natural(r['layer']) and r['layer'] == proof['layer']
              and r['round'] == proof['round_id'], 'SELECTOR_ROUND')
        check(len(r['rows']) == len(proof['origins'][rank]), 'SELECTOR_COUNT')
        for row, expected in zip(r['rows'], proof['origins'][rank]):
            if expected is None:
                check(row['kind'] in ('padding', 'dummy') and row['origin'] is None, 'MASK_CONFLICT')
            else:
                check(row['kind'] == 'valid' and row['origin'] == expected
                      and row['source_rank'] == rank, 'SELECTOR_ORIGIN')
    return routed(d, reports, mapping, topk=k, shared=shared)
