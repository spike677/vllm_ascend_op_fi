"""Offline regressions using the frozen, redacted evidence, never the NPU."""
import copy
import unittest

from projection_review21 import ROOT, decisions, judgment
from q4_preflight19 import read


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = {}
        for model in ('q4', 'v41'):
            for row in read(ROOT / (model+'-41.json'))['rows']:
                for v in row['product']:
                    cls.items[model, v['public']] = v

    def test_exact_decisions(self):
        reviewed = decisions(ROOT / 'projection-review.tsv')
        self.assertEqual(len(reviewed), 17)
        for (m, name), entry in reviewed.items():
            item = self.items[m, name]
            result = judgment(m, name, item['contract'], item['evidence'])
            self.assertEqual(result['level'], entry['level'])
            self.assertEqual(result['counterexample'], entry['counterexample'])
            self.assertFalse(result['historical_reproduction'])

    def test_same_mode_cannot_transfer(self):
        name = 'quant.batch_scale_crowding'
        item = self.items['q4', name]
        self.assertEqual(judgment('v41', name, item['contract'], item['evidence'])['level'], '证据不足')
        self.assertEqual(judgment('q4', name, item['contract'], item['native_serve'])['level'], '证据不足')
        for key, value in (('gain', 7), ('consumer', 'other'), ('semantic_version', '2.1.0')):
            self.assertEqual(judgment('q4', name, dict(item['contract'], **{key:value}),
                                      item['evidence'])['level'], '证据不足')

    def test_changed_receipt_cannot_reuse_digest(self):
        name = 'weight.scale_corruption'
        item = self.items['v41', name]
        for change in ('missing', 'metrics', 'restoration', 'duplicate', 'site', 'version', 'profile'):
            test = copy.deepcopy(item['evidence'])
            record, = [e for e in test['evidence'] if e['mode']=='dcat']
            if change=='missing':
                record['ranks'].pop()
            elif change=='metrics':
                record['ranks'][0]['metrics'].clear()
            elif change=='restoration':
                record['ranks'][0]['physical_recovery'][1]['restored_sha256']='x'
            elif change=='duplicate':
                test['evidence'].append(record)
            elif change=='site':
                record['site'] = 'decoy'
            elif change=='version':
                test['implementation'] = 'new'
            else:
                record['profiles'][0]['capacity'] = 8
            self.assertEqual(judgment('v41', name, item['contract'], test)['level'], '证据不足', change)


if __name__=='__main__':
    unittest.main()
