"""Offline provenance checks for the Qwen4 non-SP DP AllGather path.

The arguments are independent observations of one call. This module does not
patch a forward or issue a collective. No row is inferred from its value.
"""
from dataclasses import dataclass

import torch

from replica_routes import check, natural


@dataclass(frozen=True)
class Gather:
    origins: tuple
    active: tuple
    owners: dict
    local_rows: tuple
    local_valid: tuple
    gate: torch.Tensor


def _matrix(x, rows, width, dtype):
    return (isinstance(x, torch.Tensor) and x.device.type == 'cpu'
            and x.shape == (rows, width) and x.dtype == dtype)


def _equal(x, reference):
    return (_matrix(x, *reference.shape, reference.dtype)
            and torch.equal(x.contiguous().view(torch.uint8),
                            reference.contiguous().view(torch.uint8)))


def _owners(records):
    owners = {}
    for r in records:
        mapping = r['expert_map']
        check(len(mapping) == 256 and all(type(i) is int and i >= -1 for i in mapping)
              and sorted(i for i in mapping if i >= 0) == list(range(128)), 'LOCAL_EXPERT_MAP')
        for expert, slot in enumerate(mapping):
            if slot >= 0:
                check(expert not in owners, 'EXPERT_OVERLAP')
                owners[expert] = r['rank']
    check(len(owners) == 256, 'EXPERT_MISSING')
    return owners


def gather_step(domain, boots, layer, records):
    """Check a single DP collective generation and the two *local* returns.

    A row with no origin is a transport placeholder. A nonempty scheduler row
    can have all-zero input. The two kinds must stay distinguishable.
    """
    check(domain.profile == 'q4' and domain.dispatch == 'AllGather'
          and all(len(g) == 1 for g in domain.tp) and natural(layer), 'GATHER_SCOPE')
    dp = tuple(g[0] for g in domain.tp)
    check(len(records) == 2 and {r['rank'] for r in records} == set(dp) == set(boots)
          and all(type(b) is str and b for b in boots.values())
          and len(set(boots.values())) == 2, 'GATHER_MEMBERS')
    by_rank = {r['rank']:r for r in records}
    ordered = [by_rank[rank] for rank in dp]
    for e, r in enumerate(ordered):
        check(natural(r['rank']) and natural(r['engine']) and r['engine'] == e
              and r['boot'] == boots[dp[e]] and r['run'] == domain.run
              and natural(r['step']) and r['step'] == domain.step
              and natural(r['layer']) and r['layer'] == layer
              and r['tp'] == domain.tp[e] and r['dp'] == dp and r['ep'] == domain.ep,
              'GATHER_PROVENANCE')
        check(r['dispatch'] == domain.dispatch and r['sp'] is False and natural(r['pcp']) and r['pcp'] == 1
              and r['hash_router'] is False and r['remapped'] is False
              and natural(r['dispatch_count']) and r['dispatch_count'] == 1, 'GATHER_BRANCH')
        rows = r['local_origins']
        check(type(rows) is tuple and rows and all(o is None or o.engine == e and o in domain.origins for o in rows)
              and r['dummy'] is (not any(o is not None for o in rows)), 'GATHER_LOCAL')
        check(_matrix(r['local_gate'], len(rows), 256, torch.float32)
              and _matrix(r['local_hidden'], len(rows), 2048, torch.bfloat16), 'GATHER_INPUT')

    owners = _owners(ordered)
    extent = tuple(len(r['local_origins']) for r in ordered)
    height = max(extent)
    origins = tuple(o for r in ordered for o in
                    (*r['local_origins'], *([None] * (height-len(r['local_origins'])))))
    active = tuple(i for i,o in enumerate(origins) if o is not None)
    check(len(active) == len(domain.origins) and
          {origins[i] for i in active} == set(domain.origins), 'GATHER_ORIGIN_COVERAGE')
    def pack(field):
        return torch.cat([torch.nn.functional.pad(r[field], (0,0,0,height-n))
                          for r,n in zip(ordered, extent)])
    gate, hidden = pack('local_gate'), pack('local_hidden')
    for r, n in zip(ordered, extent):
        check(r['gathered_origins'] == origins and r['max_tokens_across_dp'] == height,
              'GATHER_ORDER')
        check(_equal(r['prepared_gate'], gate) and _equal(r['prepared_hidden'], hidden),
              'GATHER_CONTENT')
        check(_matrix(r['combined'], 2*height, 2048, torch.bfloat16)
              and _equal(r['reduce_scatter_arg'], r['combined'])
              and r['scatter_group'] == dp and r['scatter_done'] is True
              and _matrix(r['scattered'], height, 2048, torch.bfloat16), 'SCATTER_INPUT')
        check(_equal(r['finalized'], r['scattered'][:n])
              and _equal(r['local_reader'], r['finalized'])
              and r['reader_origins'] == r['local_origins'], 'LOCAL_FINALIZE')
    # Restricted two-input reference for finite CPU controls. This cannot
    # establish execution or the numerical behavior of a device collective.
    expected = torch.add(*(r['reduce_scatter_arg'] for r in ordered))
    check(torch.isfinite(expected).all().item() and all(
        _equal(r['scattered'], expected[e*height:(e+1)*height])
        for e, r in enumerate(ordered)), 'SCATTER_SOURCE')
    return Gather(origins, active, owners, extent,
                  tuple(sum(o is not None for o in r['local_origins']) for r in ordered), gate)
