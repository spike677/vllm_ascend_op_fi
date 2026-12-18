"""Offline report consistency and effect attribution checks."""
from copy import deepcopy
import unittest

from tools.service_validation.projection_coverage import check_pair, worker_checks, compare, combine


class Coverage(unittest.TestCase):
    def test_text_missing_only_in_work(self):
        x = dict(index=1, input_sha256='a', text='yes', tokens=[4])
        out, = compare([x], [dict(x, text='', tokens=[0])], [x])
        self.assertTrue(out['on_token_changed'])
        self.assertIsNone(out['on_text_changed'])
        self.assertIs(out['off_token_changed'], False)
        self.assertIs(out['off_text_changed'], False)
        for bad in (dict(x, index=2), dict(x, input_sha256='b'), dict(x, tokens=[])):
            with self.assertRaises(ValueError):
                compare([x], [bad], [x])
        with self.assertRaisesRegex(ValueError, 'CHOICE'):
            compare([x, x], [x], [x])

    def test_any_order_but_same_prompt_and_choice(self):
        a = dict(index=1, input_sha256='a', text='yes', tokens=[4])
        b = dict(index=2, input_sha256='b', text='no', tokens=[9])
        x, y = compare([a,b], [b,a], [dict(b,tokens=[0]),a])
        self.assertFalse(x['off_token_changed'])
        self.assertTrue(y['off_token_changed'])
        self.assertFalse(y['off_text_changed'])

    def test_dual_scope_and_totals(self):
        c = dict(name='example', public='label', version='2')
        wave = dict(calls=[1,1], hits=[1,1], readers=[1,2])
        rows = [dict(variant=c['name'], public=c['public'], version='2',
                     program=p, scope='sel', distribution=[{}, {}], waves=[wave], states_restored=True, both=True,
                     persistent=True, change_on_all_paths=True, qualification_granted=False, **wave)
                for p in ('dcat', 'dcatpfi-registry')]
        self.assertTrue(check_pair(rows, c))
        for changes in (dict(version='1'), dict(scope='different'), dict(program='dcat'),
                        dict(calls=[1,2]), dict(hits=[1]), dict(states_restored=False),
                        dict(qualification_granted=True)):
            with self.assertRaises(ValueError):
                check_pair([rows[0], dict(rows[1], **changes)], c)
        self.assertFalse(check_pair([rows[0], dict(rows[1],change_on_all_paths=False)], c))

    def test_full_members_and_restoration(self):
        group=[dict(rank=i,boot=str(i)) for i in (7,3,12)]
        clean=[dict(w,generation=7,name='test',service='server',ok=True,restored=True,
                    bytes_verified=True,idle_audit=True,synchronized=True,hooks=0,leases=0,
                    bindings=0,owners=0,binding=None,report=dict(idle=True,pins=0)) for w in group]
        worker_checks(clean,group,7,'server','test')
        for changes in (dict(boot='restart'), dict(leases=1), dict(generation=6),
                        dict(bytes_verified=False),dict(restored=False),dict(rank=7)):
            bad=deepcopy(clean)
            bad[1].update(changes)
            with self.assertRaises(ValueError):
                worker_checks(bad,group,7,'server','test')
        for bad in (clean[:-1], clean[::-1]):
            with self.assertRaises(ValueError):
                worker_checks(bad,group,7,'server','test')

    def test_window_reuse_does_not_double_count(self):
        x = dict(run='run-0',archive_sha='sealed')
        for y in (x,dict(x,run='other'),dict(x,archive_sha='other')):
            with self.assertRaisesRegex(ValueError, 'DUPLICATE_WINDOW'):
                combine([x,y])
