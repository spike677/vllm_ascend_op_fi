import copy,unittest
from m_inject_review import review_inject, review_baseline, registry_arguments, review_catalogue
from m_window import validate_root,validate_launch
from pathlib import Path

class MWindowTests(unittest.TestCase):
    def test_registry_is_not_dcat_grammar(self):
        for verb,action in [('show','show'),('inject','enable'),('query','status'),('clean','disable')]:
            self.assertEqual(registry_arguments(verb,'norm.output_gain'),[action,'norm.output_gain'])
        self.assertEqual(registry_arguments('list'),['list'])
        with self.assertRaises(ValueError):registry_arguments('inject')

    def test_catalogue_requires_all_public_names_and_both_ranks(self):
        PUBLIC={'public'+str(i):dict(internal_names=['internal'+str(i)]) for i in range(65)}
        PUBLIC['public0']['internal_names']+=['internal65','internal66']
        recipes={n:dict(environment=dict(state='available_unvalidated',environment_sha256='a'*64)) for v in PUBLIC.values() for n in v['internal_names']}
        data=dict(public_catalogue=PUBLIC,ranks=[dict(rank=r,ok=True,value=dict(recipes=recipes)) for r in (0,1)])
        text='\n'.join(n+'  可用；环境未验证' for n in PUBLIC)
        self.assertEqual(review_catalogue(data,text)['internal_names'],67)
        with self.assertRaisesRegex(ValueError,'DISPLAY_NAME_MISSING'):review_catalogue(data,text.split('\n',1)[1])
        data['ranks'].pop()
        with self.assertRaisesRegex(ValueError,'RANKS_MISSING'):review_catalogue(data,text)

    def test_cold_is_not_the_repeat_baseline(self):
        cold=dict(nonfinite=False,hashes=['cold'],choices=['17'])
        baseline=dict(nonfinite=False,hashes=['stable'],choices=['17'])
        result=review_baseline(cold,baseline,copy.deepcopy(baseline))
        self.assertTrue(result['post_warmup_bitwise_equal'])
        self.assertFalse(result['cold_bitwise_equal'])

    def test_warm_baseline_drift_and_nonfinite_still_reject(self):
        baseline=dict(nonfinite=False,hashes=['stable'],choices=['17'])
        for field,value in [('hashes',['changed']),('choices',['18']),('hashes',[])]:
            drift=dict(baseline,**{field:value})
            with self.assertRaisesRegex(ValueError,'M_BASELINE_UNSTABLE'):
                review_baseline(baseline,baseline,drift)
        for index in range(3):
            rows=[dict(baseline) for _ in range(3)];rows[index]['nonfinite']=True
            with self.assertRaisesRegex(ValueError,'M_BASELINE_NONFINITE'):
                review_baseline(*rows)

    def test_success_requires_consumer_proof(self):
        with self.assertRaisesRegex(ValueError,'HIT_CONSUMPTION'):
            review_inject({'exit_code':0},False)
        self.assertTrue(review_inject({'exit_code':0,'verification':{'status':'HIT_AND_CONSUMER_PROVEN'}},False))

    def test_zero_hit_needs_restoration_not_only_exit4(self):
        row=dict(exit_code=4,automatic_clean=True,recovery_proven=True,service_healthy=True,
                 code='M2_CONSUMER_NOT_OBSERVED:visual',verification=dict(
                     baseline=dict(output_sha256='a'*64),restored=dict(output_sha256='a'*64)))
        self.assertTrue(review_inject(row,True))
        for key in ('automatic_clean','recovery_proven','service_healthy'):
            bad=copy.deepcopy(row);bad[key]=False
            with self.assertRaises(ValueError):review_inject(bad,True)
        bad=copy.deepcopy(row);bad['verification']['restored']['output_sha256']='b'*64
        with self.assertRaises(ValueError):review_inject(bad,True)
        bad=copy.deepcopy(row);bad['code']='M2_STALE_OWNER_OR_GENERATION'
        with self.assertRaisesRegex(ValueError,'UNEXPECTED_REASON'):review_inject(bad,True)

    def test_window_scope_and_no_preemption(self):
        root=Path('/home/project/m-a2-20261207/m01')
        config=dict(container='dcat-v11-m-m01',mode='daily',executor='m_executor.py',card_policy='NEVER_STOP_OTHERS')
        validate_root(root,config)
        config['card_policy']='STOP_OTHERS'
        with self.assertRaisesRegex(ValueError,'CARD_POLICY'):validate_root(root,config)

if __name__=='__main__':unittest.main()
