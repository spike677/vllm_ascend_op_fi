import unittest,copy
from p3_isolated_trials import sites_from_bindings,remaining_sites
class IsolatedTests(unittest.TestCase):
    def bindings(self):return {'results':[dict(rank=r,ok=True,value=dict(targets=[dict(site='layers.0.mlp'),dict(site='layers.1.mlp')])) for r in (3,7,9,11)]}
    def test_all_actual_members_exact_target(self):
        b=self.bindings();self.assertEqual(len(sites_from_bindings(b,(3,7,9,11))),2)
        b['results'].pop()
        with self.assertRaisesRegex(AssertionError,'BINDING_RANKS'):sites_from_bindings(b,(3,7,9,11))
    def test_glob_or_partial_target_sets_rejected(self):
        b=self.bindings();b['results'][0]['value']['targets'][0]['site']='layers.*'
        with self.assertRaisesRegex(AssertionError,'EXACT_FILTER'):sites_from_bindings(b,(3,7,9,11))
        b=self.bindings();b['results'][0]['value']['targets'].pop()
        with self.assertRaisesRegex(AssertionError,'TARGETS_DIFFER'):sites_from_bindings(b,(3,7,9,11))
    def test_prior_passes_not_rerun_or_missing(self):
        p=dict(all_sites=['a','b'],pending_sites=['b'],prior_proven_sites=['a'])
        self.assertEqual(remaining_sites(['a','b'],p),['b'])
        p['pending_sites']=[]
        with self.assertRaisesRegex(AssertionError,'PLAN_INCOMPLETE'):remaining_sites(['a','b'],p)
if __name__=='__main__':unittest.main()
