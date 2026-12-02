import copy,unittest
import test_effect_consistency as fixtures
from dcatpfi_tools.equivalence import ENVIRONMENT_FIELDS,review_final,plan_final


class FinalEquivalence(unittest.TestCase):
    def setup_records(self):
        a=fixtures.Consistency().record('a');b=copy.deepcopy(a)
        b['implementation_sha256']='b'*64
        for w in b['worker_identity']:
            w['process_start_identity']=w['process_start_identity']+'9'
        env={k:'present' for k in ENVIRONMENT_FIELDS};env['safetensors_index_sha256']={'index':'a'*64}
        env.update(model_config_sha256='a'*64,quant_model_description_sha256='b'*64,
                   tp=2,eager=True,deployment_parameters={'max_model_len':1024},range={'max_tokens':4})
        return a,b,dict(first_environment=env,final_environment=copy.deepcopy(env),semantic_identity='c'*64,final_semantic_identity='c'*64)

    def test_changed_release_identical_behavior_in_new_process(self):
        a,b,kw=self.setup_records();self.assertEqual(review_final(a,b,**kw)['status'],'PASSED')

    def test_no_relaxation_of_fingerprint_environment_or_process(self):
        for kind in ('fingerprint','environment','process','semantics','missing'):
            a,b,kw=self.setup_records()
            if kind=='fingerprint':b['workers'][0]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
            elif kind=='environment':kw['final_environment']['driver']='changed'
            elif kind=='process':b['worker_identity']=copy.deepcopy(a['worker_identity'])
            elif kind=='semantics':kw['final_semantic_identity']='d'*64
            else:kw['final_environment'].pop('firmware')
            with self.subTest(kind=kind):self.assertEqual(review_final(a,b,**kw)['status'],'NOT_PASSED')

    def test_final_selection_prior_items_and_rf_group_representatives(self):
        _,_,kw=self.setup_records();env=kw['first_environment']
        def row(name,cls,sha='f',environment=None):
            return dict(mechanism=name,class_id=cls,status='PASSED',implementation_sha256=sha*64,
                environment=copy.deepcopy(environment or env),review=dict(path=name+'.json',sha256='e'*64))
        entries=[row('external.row2_faulty_requant','W.quant','a'),
                 row('external.second_weight','W.quant','b'),
                 row('external.same_group_RF','W.quant'),
                 row('18.api_half','O.perturb'),row('18.variance_under4','O.perturb')]
        visual=copy.deepcopy(env);visual['profile']='vision';visual['range']['image_grid']=[1,4,4]
        entries.append(row('18.api_half','O.perturb',environment=visual))
        entries.append(dict(mechanism='failed.item',status='FAILED'))
        result=plan_final(entries,'f'*64)
        self.assertEqual(len(result['runs']),4)
        self.assertEqual(sum(r['purpose']=='PRIOR_RELEASE_EQUIVALENCE' for r in result['runs']),2)
        self.assertEqual(len(result['groups']),3)
        self.assertTrue(result['pilot_ready']);self.assertEqual(len(result['pilot']),2)
        self.assertFalse(result['qualification_granted'])
        self.assertNotIn('18.variance_under4',[r['mechanism'] for r in result['runs']])

    def test_plan_refuses_missing_deployment_and_duplicate_passes(self):
        _,_,kw=self.setup_records()
        row=dict(mechanism='18.api_half',class_id='O.perturb',status='PASSED',
                 implementation_sha256='f'*64,environment=kw['first_environment'],review=dict(path='pass.json',sha256='a'*64))
        with self.assertRaisesRegex(ValueError,'DUPLICATE'):plan_final([row,copy.deepcopy(row)],'f'*64)
        row['environment']['range']={}
        with self.assertRaisesRegex(ValueError,'DEPLOYMENT_FACTS'):plan_final([row],'f'*64)
