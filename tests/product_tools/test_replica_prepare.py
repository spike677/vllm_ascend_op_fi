"""Cross-check the archived AllToAll and MC2 row geometry against real tensor_split."""
from dataclasses import replace
import unittest

import torch

from fault_injection.b3.service_moe_sources import SOURCES
from replica_prepare import review_prepare, selection_after_prepare, source_indices
from replica_routes import overflow_reference
from test_replica_routes import domain, reports, Q, V


def case(tp=V, branch='MC2', sp=False, busy=17):
    model, width = ('v41', 384) if tp == V else ('q4', 256)
    d = replace(domain(tp, (busy, 0), branch), profile=model)
    boots = {r: f'boot-{r}' for r in d.ep}
    # The second DP has a transport row, but no local scheduler origin.
    src = [d.origins[:2] + (None,) + d.origins[2:], (None,)]
    t = len(tp[0])
    if sp:
        src = [s + (None,) * (-len(s) % t) for s in src]
    rows = []
    for engine, group in enumerate(tp):
        gate = torch.arange(len(src[engine])*width, dtype=torch.float32).reshape(-1, width)
        gate[0].zero_()
        for local, rank in enumerate(group):
            scores = torch.tensor_split(gate, t)[local] if sp else gate
            origin = src[engine]
            if sp:
                origin = origin[local*len(scores):(local+1)*len(scores)]
            length = len(scores)
            mc = branch == 'MC2'
            padded = (max(len(s) for s in src)//t + 1)*t if mc else None
            target = (padded//t if sp else padded) if mc else (length if sp else max(length, t))
            idx = torch.arange(length)
            extra = target - length
            if extra:
                scores_pad = torch.nn.functional.pad(scores, (0, 0, 0, extra))
                idx = torch.nn.functional.pad(idx, (0, extra), value=-1)
            else:
                scores_pad = scores
            if not sp:
                scores_pad = torch.tensor_split(scores_pad, t)[local]
                idx = torch.tensor_split(idx, t)[local]
            indices = tuple(None if i < 0 else i for i in idx.tolist())
            out = tuple(None if i is None else origin[i] for i in indices)
            mask = (tuple(i is not None for i in indices) if mc else None)
            runner = None
            if tp == Q and mc:
                runner = tuple(o is None for o in out)
                mask = tuple(not x for x in runner)
            rows.append(dict(run=d.run, step=d.step, boot=boots[rank], rank=rank, layer=4, round='g3',
                             tp=group, ep=d.ep, engine=engine, dispatch=branch, selected=branch, calls=1,
                             source_sha=SOURCES[model]['vllm_ascend.ops.fused_moe.prepare_finalize'],
                             runner='v1' if tp == V else 'v2', profile_run=False, hash_router=False,
                             pcp=1, sp=sp, replace_allreduce=sp, padded=padded, source=origin, prepared_origins=out,
                             indices=indices, gate=scores, prepared=scores_pad, selector_input=scores_pad,
                             runner_padding=runner, global_bs=0, dispatch_mask=mask, combine_mask=mask))
    return d, boots, 4, 'g3', tuple(src), rows[::-1]


def observed(proof):
    d = proof['domain']
    k, n = (8, 256) if d.profile == 'q4' else (6, 384)
    # Reserve one expert on the otherwise empty DP, contacted by every valid row.
    remote = d.ep.index(d.tp[1][0])
    ids = [(remote,) + tuple(range(20+i*k, 20+i*k+k-1)) for i in range(len(d.origins))]
    mapping = tuple(range(n))
    base, owners, order = reports(d, ids, mapping, reverse=True)
    events = []
    for r in base:
        rank = r['rank']
        data = {a['origin']: a for a in r['rows'] if a['kind'] == 'valid'}
        rows = [data[o] if o is not None else dict(kind='padding', origin=None)
                for o in proof['origins'][rank]]
        events.append(dict(r, layer=4, round='g3', boot=proof['boots'][rank], rows=rows))
    return events, owners, order, mapping


class Prepare(unittest.TestCase):
    def test_tensor_split_unequal_vs_aligned(self):
        self.assertEqual([sum(i is not None for i in source_indices('AllToAllV', 8, r, False, 17, None))
                          for r in range(8)], [3,2,2,2,2,2,2,2])
        self.assertEqual([sum(i is not None for i in source_indices('MC2', 8, r, False, 17, 24))
                          for r in range(8)], [3,3,3,3,3,2,0,0])

    def test_source_and_destination_order_independent(self):
        for tp in (Q, V):
            for branch in ('AllToAllV', 'MC2'):
                for sp in (True, False):
                    proof = review_prepare(*case(tp, branch, sp))
                    d = proof['domain']
                    events, owners, order, mapping = observed(proof)
                    plan = selection_after_prepare(proof, events, mapping, 1)
                    self.assertEqual(len(plan.plan.logical), 17)
                    self.assertEqual(len(proof['valid_scores']), 17)
                    self.assertEqual(proof['valid_scores'][0].count_nonzero().item(), 0)
                    self.assertFalse(any(o.engine for o in d.origins))
                    self.assertFalse(proof['consumption_proven'] or proof['dispatch_order_proven'])
                    if tp == V and branch == 'MC2':
                        self.assertTrue(any(proof['active_nonbusiness'].values()))
                    weights = torch.ones((17, plan.plan.width))
                    result, stats = overflow_reference(d, plan, owners, order, weights)
                    self.assertIn(owners[stats['expert']], d.tp[1])
                    self.assertEqual(stats['assigned'], 17)
                    self.assertTrue(torch.all(result[:, 1:] == 1).item())
                    self.assertEqual(result[-1, 0].item(), 1)
                    self.assertEqual(result[0, 0].item(), 0)

    def test_bad_inputs_and_missed_round(self):
        for key, value in [('rank', 77), ('step', 2), ('layer', 3), ('boot', 'old'),
                           ('dispatch', 'AllToAllV'), ('selected', 'FusedMC2'), ('ep', ()),
                           ('hash_router', True), ('source_sha', 'x'), ('source', ()),
                           ('sp', True), ('replace_allreduce', True), ('runner', 'v2'), ('profile_run', True), ('padded', 5),
                           ('indices', ()), ('round', 'other'), ('calls', 2), ('global_bs', 1)]:
            data = case()
            data[-1][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                review_prepare(*data)
        data = case()
        data[-1].pop()
        with self.assertRaisesRegex(ValueError, 'MEMBERS'):
            review_prepare(*data)

    def test_origin_cannot_be_inferred_from_equal_values(self):
        data = case()
        row = data[-1][-1]
        row['prepared_origins'] = row['prepared_origins'][::-1]
        for r in data[-1]:
            r['gate'].zero_()
            r['prepared'].zero_()
        with self.assertRaisesRegex(ValueError, 'SLICE_ORIGIN'):
            review_prepare(*data)

    def test_direct_edges_and_split_copies(self):
        data = case(Q, 'AllToAllV', True)
        row = data[-1][-1]
        row['prepared'] = row['selector_input'] = row['prepared'].clone()
        with self.assertRaisesRegex(ValueError, 'DIRECT_INPUT'):
            review_prepare(*data)
        data = case()
        row = data[-1][-1]
        row['selector_input'] = row['prepared'].clone()
        with self.assertRaisesRegex(ValueError, 'SELECTOR_INPUT'):
            review_prepare(*data)
        data = case()
        data[-1][-1]['prepared'][0, 0] = -0.0
        with self.assertRaisesRegex(ValueError, 'PREPARED_SCORES'):
            review_prepare(*data)

    def test_selector_join_rejects_mismatched_logical_origin(self):
        proof = review_prepare(*case())
        for problem in ('origin', 'round', 'padding', 'missing', 'owner'):
            events, _, _, mapping = observed(proof)
            e = next(r for r in events if r['rank'] == V[0][0])
            if problem == 'origin': e['rows'].reverse()
            if problem == 'round': e['round'] = 'stale'
            if problem == 'padding': e['rows'][2] = e['rows'][0]
            if problem == 'missing': events.pop()
            if problem == 'owner': e['rows'][0]['source_rank'] = V[0][1]
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                selection_after_prepare(proof, events, mapping, 1)
