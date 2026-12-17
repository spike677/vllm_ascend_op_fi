"""Counterexamples for the row 38 offline replay. Never use a real process group."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/service_validation'))
import collective_replay as replay

REPORTS = ROOT/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20'


def source(key):
    return json.loads((REPORTS/('comm38-abi-'+key+'.json')).read_bytes())


class CollectiveReplayTests(unittest.TestCase):
    def test_four_images(self):
        images = json.loads((REPORTS/'visual-paths39.json').read_bytes())
        for key in ('q2','q3','v2','v3'):
            record = source(key)
            actual = replay.compare(record, images[key]['image'])
            self.assertNotEqual(actual['b3'], actual['blue'])

    def test_changes(self):
        source_doc = source('q2')
        for bad in ('family','transport','provider','probe','signed_zero','step','control'):
            item = copy.deepcopy(source_doc)
            a = item['arithmetic']['blue']
            if bad == 'family':
                item['arithmetic']['blue'] = item['arithmetic']['b3']
            elif bad == 'transport':
                a['transport_compiled'] = True
            elif bad == 'provider':
                item['libraries']['libhccl.so']['nearest'] = 'other'
            elif bad == 'probe':
                item['probe'] = '0'*64
            elif bad == 'signed_zero':
                a['samples']['tie']['output'][3] = 0
            elif bad == 'step':
                a['samples']['tie']['step_f32'] = '00000000'
            else:
                item['control'] = True
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay.compare(item, item['image'])

    def test_map_is_per_worker(self):
        x = source('v2')
        live = json.loads((REPORTS/'vvis42-decode-mapped.json').read_bytes())
        self.assertFalse(replay.mapped(x,live)['call_proven'])
        with self.assertRaises(ValueError):
            replay.mapped(source('v3'),live)
        live['ranks'][1]['libraries'].remove(x['libraries']['libhccl.so']['path'])
        with self.assertRaisesRegex(ValueError, 'MAP'):
            replay.mapped(x,live)

    def test_mixed_algorithms(self):
        result = replay.counterexample()
        self.assertNotEqual(result['per_rank_sum'],result['shared_sum'])
        self.assertEqual(result['local'][1],result['shared'][1])
        self.assertNotEqual(result['local'][0],result['shared'][0])
        self.assertEqual(replay.expected('blue','zero')['output'],[0,32768,0,32768])
        self.assertEqual(replay.expected('blue','tie')['output'][2:],[0,32768,16384,49152,16384,49152])
        self.assertNotEqual(replay.expected('blue','tie'),replay.expected('b3','tie'))

class TPOrderingTests(unittest.TestCase):
    def test_noncontiguous_wrong_order_and_missing(self):
        from collective_history import ordered
        members=[4,2,10,12,0,14,6,8]
        rows=[dict(tp=members,rank=r,tp_rank=i) for i,r in enumerate(members)]
        self.assertEqual(ordered(members,list(reversed(rows))),rows)
        for bad in (rows[1:],rows[1:]+rows[1:2],rows[:-1]+[dict(rows[-1],tp=members[::-1])],
                    rows[:-1]+[dict(rows[-1],tp_rank=1)]):
            with self.assertRaises(ValueError):
                ordered(members,bad)
