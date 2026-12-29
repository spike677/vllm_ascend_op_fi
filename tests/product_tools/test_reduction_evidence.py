"""Adversarial reduction controls, independent of availability of an NPU."""
import unittest

import torch
from fault_injection.b3.service_reduction_ops import orders
from tools.service_validation.reduction import compare, sample_check


class Contrast(unittest.TestCase):
    def test_segmented_gemm_change_without_order_change(self):
        parts = torch.tensor([256,1,1,1,1,256] + [0]*26, dtype=torch.bfloat16).reshape(32,1,1)
        forward, reverse, tree = orders(parts)
        oracle = parts.double().sum().bfloat16()
        self.assertEqual((forward.item(), reverse.item(), oracle.item()), (512,512,516))
        counts = dict(order_deltas=int(forward != reverse), tree_deltas=int(tree != forward),
                      baseline_deltas=int(forward != oracle), output_deltas=int(reverse != oracle))
        verdict = compare(counts, elements=1, received=True)
        self.assertFalse(verdict['order_sensitive'])
        self.assertTrue(verdict['segmented_forward_differs'])
        self.assertTrue(verdict['output_affected'])
        self.assertFalse(compare(counts, elements=1, received=False)['output_affected'])

    def test_order_change_and_no_observed_output_effect(self):
        d = dict(order_deltas=1, tree_deltas=0, baseline_deltas=1, output_deltas=0)
        verdict = compare(d, elements=2, received=True)
        self.assertTrue(verdict['order_sensitive'])
        self.assertFalse(verdict['output_affected'])

    def test_invalid_math_or_missing_counts(self):
        d = dict(order_deltas=0, tree_deltas=0, baseline_deltas=1, output_deltas=1)
        for patch in ({'tree_deltas':True}, {'tree_deltas':-1}, {'baseline_deltas':0},
                      {'output_deltas':3}, {'order_deltas':None}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                compare(d | patch, elements=2, received=True)
        with self.assertRaises(ValueError):
            compare({'status':'CHANGED'}, elements=1, received=True)

    def test_gather_and_same_scope_required(self):
        f = dict(rows=4, valid=[0,2], valid_rows=2, local_columns=16, groups=32,
                 dtype='torch.bfloat16', forward='0'*64, reverse='1'*64, tree='2'*64,
                 original='0'*64, hidden='3'*64, received='1'*64,
                 order_deltas=1, tree_deltas=2, output_deltas=1, baseline_deltas=0)
        self.assertTrue(sample_check(f,16)['order_sensitive'])
        for patch in ({'received':'0'*64}, {'forward':'1'*64}, {'valid':[0,0]},
                      {'valid':[0,4]}, {'groups':16}, {'dtype':'torch.float16'},
                      {'local_columns':32}, {'tree_deltas':33}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                sample_check(f | patch,16)

def receipts(adapter, micro):
    """Drive both real binding objects with a small, local CPU vocabulary."""
    from copy import deepcopy
    import json
    import sys
    from types import SimpleNamespace as NS
    from unittest.mock import patch
    from test_service_reduction_binding import Binding, Runner, NAME, SPEC
    from tools.service_validation.vocabulary_trial75 import dimensions

    def wire(x):
        return json.loads(json.dumps(deepcopy(x)))

    size, _ = dimensions(micro)
    group = [0,1]
    waves = [{},{}]
    final = {}
    for rank in group:
        tp = NS(rank_in_group=rank, ranks=group)
        with patch.dict(sys.modules, {'vllm.distributed.parallel_state':NS(get_tp_group=lambda:tp)}):
            runner = Runner(group,rank)
            b = Binding(runner,runner.head,adapter,None,measure=True,role=SPEC.role)
            stamp = dict(service='cpu',owner='review',generation=1)
            for phase in ('drained','applied'):
                b.step(phase,dict(stamp,action='enable'),NAME)
            for turn in waves:
                runner.sample(torch.ones(2,512,dtype=torch.bfloat16),runner.input_batch)
                turn[rank] = wire(b.snapshot())
            for phase in ('drained','applied'):
                end = b.step(phase,dict(stamp,action='disable'),NAME)
            final[rank] = wire(end['final'])
    # Only scale the metadata for the static TP2 reviewer. Never claim actual
    # large-model execution or change any measured counts in these fixtures.
    for reports in (*waves, final):
        for rank, report in reports.items():
            p = report['reduction']['partition']
            p.update(org_vocab_size=size, vocab_size=size, org_vocab_size_padded=size,
                     vocab_size_padded=size, weight_rows=size//2)
            lo = rank*(size//2)
            for name in p['shard']:
                p['shard'][name] = size if name.startswith(('added_', 'padded_added_')) else (
                    lo if name.endswith('_start_index') else lo+size//2)
    return waves[0], waves[1], final


class RankEvidence(unittest.TestCase):
    def test_real_counters_and_independent_batches(self):
        from copy import deepcopy
        from fault_injection.b3.service_reduction import Q4Reduction,V41Reduction
        from tools.service_validation import reduction
        for adapter, micro in ((Q4Reduction,False),(V41Reduction,True)):
            with self.subTest(adapter=adapter):
                a, b, end = receipts(adapter,micro)
                one = reduction.wave(a, {0:{},1:{}}, micro=micro)
                two = reduction.wave(b, a, micro=micro)
                self.assertEqual(one,two)
                self.assertEqual(one['comparison']['order_deltas'],16)
                self.assertTrue(one['comparison']['order_sensitive'])
                for rank,r in end.items():
                    reduction.recovery(r,rank,micro)
                    reduction.sample_check(r['examples']['1']['read'],8)
                for field,value in (('groups',16), ('accumulator_dtype','torch.float32'),
                                    ('reverse_received_rows',1), ('joined',0), ('tree_deltas',-1)):
                    change = deepcopy(b)
                    change[1]['reduction'][field] = value
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        reduction.wave(change,a,micro=micro)
                with self.assertRaises(ValueError):
                    reduction.wave({0:b[0]},a,micro=micro)
                with self.assertRaises(ValueError):
                    reduction.wave(b,b,micro=micro)

    def test_gate_requires_two_separate_claims(self):
        from copy import deepcopy
        from fault_injection.b3.service_catalogue import describe, ORDER_NAME
        from tools.service_validation.replay.decisions import binding
        from tools.service_validation import reduction
        recipe = describe(ORDER_NAME,'q4','language_model.lm_head')
        reduction.recipe_check(recipe)
        record = dict(order_deltas=0, baseline_deltas=2, output_deltas=2, tree_deltas=1)
        ranks = {str(rank):dict(reduction.compare(record, elements=4, received=True),
                               valid_rows=1, valid_batches=1, consumed=1,hits=1,failed=0)
                 for rank in range(2)}
        route = dict(reduction=dict(by_rank=ranks,verified=True,comparison=reduction.compare(
                         {k:v*2 for k,v in record.items()},elements=8,received=True)),
                     audit=True, recovery='state_verified', proof='a'*64, query='b'*64,
                     counts={str(i):dict(hits=1,consumed=1) for i in range(2)})
        case = dict(recipe=recipe, routes=dict(dcat=route,cfe=deepcopy(route)),
                    measurement=deepcopy(route))
        joined = dict(variants={reduction.PUBLIC:case}, formal='f', measured='m',
                      formal_archive='0'*64, measurement_archive='1'*64, artifact='2'*64)
        doc = reduction.report(joined)
        self.assertFalse(doc['order_sensitive_in_all'])
        self.assertTrue(doc['output_affected_in_all'])
        self.assertIn('| dcat | 8 | 0 | 4 | 4 | 2 | 未证实 | 已证实 |',reduction.markdown(doc))
        claim = dict(grade='原机理一致',gain='32',row='19',version='3.0.0',
                     reader=reduction.READER,finding='test',counterexample='control')
        with self.assertRaisesRegex((RuntimeError,ValueError),'ORDER_UNPROVEN'):
            binding(claim,case)
        wrong = deepcopy(joined)
        wrong['variants'][reduction.PUBLIC]['measurement']['reduction']['by_rank']['1']['reverse_received']=False
        with self.assertRaises(ValueError):
            reduction.report(wrong)
