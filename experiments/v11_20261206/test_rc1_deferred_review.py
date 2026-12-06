import copy,unittest,pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'b3_full_20261205'))
from rc1_deferred_review import coverage,replacement,NAME,LONG

class DeferredProfileTests(unittest.TestCase):
    def fixture(self):
        text=['language_model.'+str(i) for i in range(176)];visual=['visual.'+str(i) for i in range(55)]
        return text+visual,text,dict(failed=0,applied=2112,consumed=2112,restored=2112)

    def test_only_exact_visual_gap_can_be_deferred(self):
        expected,sites,counts=self.fixture();self.assertEqual(len(coverage(expected,sites,counts)),55)
        sites[0]='visual.0'
        with self.assertRaisesRegex(ValueError,'NON_VISUAL'):coverage(expected,sites,counts)

    def test_bad_consumption_recovery_or_counts_are_not_a_profile_gap(self):
        for key in ('failed','applied','consumed','restored'):
            expected,sites,counts=self.fixture();counts[key]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):coverage(expected,sites,counts)

    def replacement_fixture(self):
        expected,_,_=self.fixture()
        d=dict(public_name=NAME,window='/evidence/a11',followup_window='a13',required_profile='vision',required_target_names={str(r):expected for r in (0,1)})
        row=lambda r:dict(rank=r,targets=[dict(name=n) for n in expected],trace=dict(sites=expected.copy()))
        r=dict(public_name=NAME,status='REVIEW_PASSED',profile='vision',originals=dict(window='/evidence/a13'),cycles=[dict(ranks=[row(0),row(1)]) for _ in range(8)])
        return d,r

    def test_full_recollection_preserves_all_targets(self):
        self.assertTrue(replacement(*self.replacement_fixture())['full_recollection'])

    def test_long_replacement_requires_every_cycle_and_paired_length_proof(self):
        d,r=self.replacement_fixture();d.update(public_name=LONG,required_profile='8k');r.update(public_name=LONG,profile='8k')
        for cycle in r['cycles']:
            cycle['long_request_proofs']=[dict(tokens=t,**{stage:dict(prompt_tokens=4670) for stage in ('baseline','fault','restored')}) for t in (4,8)]
        self.assertTrue(replacement(d,r)['full_recollection'])
        for case in ('absent','short','unpaired'):
            bad=copy.deepcopy(r);p=bad['cycles'][7]['long_request_proofs']
            if case=='absent':p.pop()
            elif case=='short':p[0]['fault']['prompt_tokens']=4096
            else:p[0]['fault']['prompt_tokens']=4671
            with self.subTest(case=case),self.assertRaises(ValueError):replacement(d,bad)

    def test_no_text_partial_rank_or_short_recollection(self):
        for case in ('profile','cycle','rank','site','target','window'):
            d,r=self.replacement_fixture()
            if case=='profile':r['profile']='text'
            elif case=='cycle':r['cycles'].pop()
            elif case=='rank':r['cycles'][0]['ranks'].pop()
            elif case=='site':r['cycles'][0]['ranks'][0]['trace']['sites'].pop()
            elif case=='target':r['cycles'][0]['ranks'][0]['targets'].pop()
            else:r['originals']['window']='/evidence/a11'
            with self.subTest(case=case),self.assertRaises(ValueError):replacement(d,r)

if __name__=='__main__':unittest.main()
