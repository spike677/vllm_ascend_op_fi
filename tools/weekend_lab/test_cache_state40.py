"""Counterexamples for controlled batch comparisons and the qk15 offline replay."""
from copy import deepcopy
from functools import lru_cache
import unittest
from unittest.mock import patch

import cache_state40 as subject


class Warmup(unittest.TestCase):
    def test_width_and_truncation(self):
        base = dict(prompts=['a'], text=['b'], tokens=[[1, 2, 3, 4]])
        self.assertEqual([('a', (1, 2, 3, 4), 'b')], subject.choices(base))
        for change in (dict(text=[]), dict(tokens=[[1]]), dict(prompts=['a','b'])):
            with self.assertRaises(ValueError):
                subject.choices(dict(base, **change))

    @unittest.skipUnless((subject.OUTPUT/'qk15-gates.json').is_file()
                         and (subject.Path('.codex-tmp/dcat-blue-1215-service-qkl15/evidence.tar.gz')).is_file(),
                         'offline archives required')
    def test_evidence_bound_decision(self):
        gate = subject.read(subject.OUTPUT/'qk15-gates.json')
        joined = subject.read(subject.OUTPUT/'qk15-join.json')
        run = lru_cache(None)(subject.snapshot)
        with patch.object(subject, 'snapshot', run):
            warm = subject.prewarm()
            self.assertFalse(warm['exact_warmup'])
            self.assertTrue(all(not d['matched_width_8'] and d['matches'] for v in
                                warm['observations'].values() for d in v['differences']))
            with patch.object(subject, 'prewarm', return_value=warm):
                check = subject.reviewed_state
                self.assertEqual(check(gate['control'], gate['load'], joined), 'PLAN v1.8 §5.2')
                for field in ('isolated_after_clean', 'repeat_after_clean'):
                    altered = dict(gate['control'], **{field: {'short': ['other']}})
                    with self.assertRaisesRegex(ValueError, 'CACHE_CONTROL'):
                        check(altered, gate['load'], joined)
                altered = deepcopy(gate['load'])
                altered['evidence'][0]['cache']['restored_reset'] = False
                with self.assertRaisesRegex(ValueError, 'CACHE_PRESSURE'):
                    check(gate['control'], altered, joined)
                with self.assertRaisesRegex(ValueError, 'CACHE_PAIR'):
                    check(gate['control'], gate['load'], dict(joined, measurement_archive='another'))
