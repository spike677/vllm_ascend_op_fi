"""Offline production packet fixtures, including a remote-only expert owner."""
from copy import deepcopy
from types import SimpleNamespace
import json
import unittest

import torch

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_dispatch_ops import checked_dispatch
from fault_injection.b3.service_expert_join import Stream
from fault_injection.b3.service_expert_layers import encode_layers, layer_packets, PREFIX_SOURCE
from tools.service_validation.saturation_expert_review import analyze, last_read
from test_ep_temporary import sample


def reports(steps, *, empty=0, detail=True, clipped=False, layers=2):
    side, layout = sample()
    epoch = side[0]['epoch']
    paths = ['layer.' + str(i) for i in range(layers)]
    group = layout.members
    owners = SimpleNamespace(members=group, tp=tuple((r,) for r in group), ep=group)
    frames = [r['records'][0]['frame'] for r in side]
    for i, (rank, r) in enumerate(zip(group, side, strict=True)):
        record, = r['records']
        record['reads'][0].update(codes=1, scales=1)
        record['reads'][1].update(changed=0, reason='FUSED_SOURCE_UNEXPOSED')
        ids = torch.tensor(record['ids'])
        plan = checked_dispatch(ids, ids, torch.tensor(record['expanded']), torch.tensor(record['sizes']),
                                [Span('physical', 0, len(ids))], experts=2, local_start=i)
        ledger = Stream(rank, group, layout, detail, generation=epoch, budget=8192)
        retained = []
        for step in range(1, steps + empty + 1):
            item = dict(record, step=step)
            current = frames
            if step > steps:
                current = [frames[0], frames[0]]
                item.update(frame=current[i], frame_hash=fingerprint(current), slots=fingerprint([]),
                            owners=fingerprint([]), reads=deepcopy(record['reads']))
                for read in item['reads']:
                    read.update(valid=0, skipped=4, changed=0)
                item['reads'][0].update(codes=0, scales=0)
            if clipped and i == 1 and step == 2:
                ledger.detail = False
                r['detail_limit'] = 'EP_LAYER_BUDGET'
            if ledger.complete(item, current, plan, step):
                retained.append(item)
        r.update(steps=steps + empty, completed_steps=steps + empty, paths=paths, ticket=str(rank), pins=4,
                 rejected=0, stream=[ledger.snapshot() for _ in paths],
                 **encode_layers(epoch, rank, paths, [retained] * len(paths)))
    checked = layer_packets(side, layout, group, k=2, epoch=epoch, mode='saturation', paths=paths)
    return json.loads(json.dumps(checked)), dict(owners=owners, layout=layout, epoch=epoch, paths=paths, k=2)


class SaturationReview(unittest.TestCase):
    def test_over_4096_business_rows(self):
        previous, args = reports(4095)
        current, _ = reports(4100)
        result = analyze(current, previous=previous, **args)
        self.assertEqual(result['source_tokens'], [0, 4100])
        self.assertEqual(result['after_prefix']['steps'], 4004)
        self.assertEqual(result['after_prefix']['readers'], 32032)
        self.assertEqual(result['delta'][0]['changed'], 10)
        self.assertEqual(result['delta'][0]['remote_to_idle'], 10)
        self.assertEqual(result['delta'][1]['source_tokens'], 5)
        self.assertEqual(result['distribution'][1]['peak_valid'], 1)

    def test_after_sample_limit(self):
        previous, args = reports(260)
        current, _ = reports(265)
        result = analyze(current, previous=previous, **args)
        self.assertEqual(result['source_tokens'], [0, 265])
        self.assertEqual(result['stack_cross_engine'], 530)
        self.assertEqual(result['remote_to_idle'], 530)
        self.assertEqual(result['replayed_steps'], 96)
        self.assertFalse(result['sample_complete'])
        self.assertEqual(result['admitted_roles'], ['w13'])
        self.assertTrue(result['all_experts_observed'] and result['change_on_all_paths'])
        self.assertEqual((result['hits'], result['readers']), (1060, 2120))
        self.assertEqual(result['delta'][0]['remote_to_idle'], 10)
        self.assertEqual(result['delta'][0]['retained'], 0)
        self.assertEqual(result['delta'][0]['readers'], 20)
        self.assertEqual(result['delta'][1]['hits'], 10)
        self.assertEqual(result['after_prefix'], dict(steps=169, hits=676, readers=1352,
                                                     changed=676, remote_to_idle=338))
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            analyze(previous, previous=current, **args)

    def test_retained_and_unobserved(self):
        for detail, clipped, common in ((True, False, 3), (True, True, 1), (False, False, 0)):
            current, args = reports(3, detail=detail, clipped=clipped, layers=40)
            result = analyze(current, **args)
            self.assertEqual(result['hits'], 240)
            self.assertEqual(result['replayed_steps'], common)
            self.assertEqual(result['sample_complete'], common == 3)
            self.assertEqual(result['distribution'][0]['by_path']['layer.39']['sampled_changed'], common)
            del args['k']
            if common:
                self.assertEqual(analyze(current, **args)['k'], 2)
            else:
                with self.assertRaises(ValueError):
                    analyze(current, **args)

    def test_inconsistent_run(self):
        current, args = reports(3)
        previous, _ = reports(1)
        for key, value in (('readers', 100), ('ticket', 'stale'), ('epoch', 'b' * 64),
                           ('rejected', 1), ('first_failure', 'late'), ('pending_join', True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze([dict(current[0], **{key:value}), current[1]], previous=previous, **args)
        for bad in (current[:-1], current[::-1], [current[0]] * 2):
            with self.assertRaises(ValueError):
                analyze(bad, **args)
        side, opts = reports(3, detail=False)
        side[0]['stream'][0]['changed']['w2'] = 1
        side[0]['changed']['w2'] = 1
        side[0]['by_path']['layer.0']['changed']['w2'] = 1
        with self.assertRaisesRegex(ValueError, 'OPAQUE'):
            analyze(side, **opts)

    def test_clean_tail(self):
        for detail in (True, False):
            previous, args = reports(3, detail=detail)
            ready, _ = reports(3, empty=1, detail=detail)
            final, _ = reports(3, empty=2, detail=detail)
            self.assertEqual(last_read(previous, ready, final, **args), 2)
            rows = [dict(rank=rank, ok=True, report=dict(r, frame_source=PREFIX_SOURCE,
                    frames=[dict(size=f['size'], sha256=f['sha256']) for f in r['frames']]))
                    for rank, r in zip(args['owners'].members, ready, strict=True)]
            self.assertEqual(last_read(previous, rows, final, **args), 2)
            wrong = deepcopy(rows)
            wrong[1]['report']['by_path']['layer.1']['readers'] = 0
            with self.assertRaisesRegex(ValueError, 'JOIN'):
                last_read(previous, wrong, final, **args)
            rows[0]['report']['frames'][0]['sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                last_read(previous, rows, final, **args)
            late, _ = reports(4, detail=detail)
            with self.assertRaises(ValueError):
                last_read(previous, previous, late, **args)

class SourceAxis(unittest.TestCase):
    def test_count_per_engine_and_delivery_total(self):
        from tools.service_validation.saturation_review import check_expert_delta
        axis = [dict(local_valid=i) for i in (0, 4100)]
        proof = dict(source_tokens=[0,4100], delta=[dict(readers=2,hits=1),dict(readers=4,hits=2)])
        wave = dict(hits=[1,2],images=[2,4])
        check_expert_delta(proof,axis,4100,wave)
        for counts, total in (([4100,0],4100),([0,4100],4099),([False,4100],4100)):
            with self.assertRaisesRegex(ValueError,'CONTINUITY_EXPERT_DELTA'):
                check_expert_delta(dict(proof,source_tokens=counts),axis,total,wave)
