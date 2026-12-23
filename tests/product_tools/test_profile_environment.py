import copy
import unittest

from profile_environment import facts


class ProfileEnvironment(unittest.TestCase):
    def inputs(self):
        d=dict(hardware_device_name='A2-fixture',torch='t',torch_npu='n',vllm='v',
            vllm_ascend='a',cann=['c'],model_config_sha256='a'*64,
            quant_model_description_sha256='b'*64,safetensors_index_sha256={'w.safetensors.index.json':'c'*64},
            live_config_matches_file=True,tp=2,eager=True,max_model_len=1024,
            max_num_batched_tokens=1024,max_num_seqs=1,dtype='bf16',pp=1,dp=1)
        report=dict(configuration=[dict(rank=r,deployment=dict(d,hardware_logical_device=r)) for r in (0,1)],
            profile='text',configured_mechanisms=['m.v'],implementation_sha256='d'*64,source_manifest_sha256='e'*64)
        scalar=dict(profile='text',mechanism='m.v',implementation_sha256='d'*64,deployment_sha256='f'*64,
            worker_identity=[dict(rank=r,vllm_version='v+build',vllm_ascend_version='a') for r in (0,1)])
        host=dict(cards={str(r):dict(driver='driver',firmware='firmware',product='board') for r in (2,5)},
            software=dict(package_content={name:str(i)*64 for i,name in enumerate(
                              ('torch','torch-npu','vllm','vllm-ascend'),1)},
                          versions={'torch':'t','torch-npu':'n','vllm':'v+build','vllm-ascend':'a'},
                          cann={'metadata':'version=c\n'}),
            model_files={'config.json':'a'*64,'quant_model_description.json':'b'*64,'w.safetensors.index.json':'c'*64},
            image_digest='sha256:'+'0'*64)
        review=dict(status='SOURCE_REVIEWED_NOT_RUNTIME_OBSERVED',profile='text',mechanisms=['m.v'],
            implementation_sha256='d'*64,source_manifest_sha256='e'*64,reason='fixture explicit source inference',
            sources=[dict(path='source.py',sha256='1'*64)],
            range=dict(max_context=1024,max_tokens=4,max_num_seqs=1,single_chunk=True,image_grid=None))
        return report,scalar,host,dict(source_manifest={'source.py':dict(sha256='1'*64)},range_review=review)

    def test_content_cannot_be_inferred_from_versions_or_image(self):
        r,s,h,kw=self.inputs()
        contents=h['software'].pop('package_content')
        with self.assertRaisesRegex(ValueError,'EQUIVALENCE_CONTENT_PENDING'):
            facts(r,s,h,**kw)
        h['software']['package_content']=dict(contents, vllm='invalid')
        with self.assertRaisesRegex(ValueError,'EQUIVALENCE_CONTENT_PENDING:vllm'):
            facts(r,s,h,**kw)
        h['software']['package_content']=contents
        result=facts(r,s,h,**kw)
        self.assertEqual(result['package_content'],contents)
        self.assertIsNot(result['package_content'],contents)
        self.assertFalse(result['qualification_granted'])

    def test_source_inference_keeps_distinct_version_observations(self):
        r,s,h,kw=self.inputs();before=copy.deepcopy((r,s,h,kw))
        result=facts(r,s,h,**kw)
        self.assertEqual(result['vllm'],'v+build')
        self.assertEqual(result['runtime_reported_versions']['vllm'],'v')
        self.assertEqual(result['range_source']['kind'],'SOURCE_INFERENCE_NOT_RUNTIME_OBSERVED')
        self.assertFalse(result['qualification_granted']);self.assertEqual((r,s,h,kw),before)

    def test_observed_capabilities_require_identity_and_matching_range(self):
        r,s,h,kw=self.inputs()
        cap=dict(mechanism='m.v',registration_sha256='f'*64,range=kw['range_review']['range'])
        s['product_capabilities']=[copy.deepcopy(cap),copy.deepcopy(cap)]
        kw['range_review']=None
        self.assertEqual(facts(r,s,h,**kw)['range_source']['kind'],'OBSERVED_TWO_RANK_CAPABILITY_BODY')
        s['product_capabilities'][1]['range']['max_tokens']=16
        with self.assertRaisesRegex(ValueError,'CAPABILITY_JOIN'):facts(r,s,h,**kw)

    def test_missing_inference_or_wrong_source_is_never_defaulted(self):
        r,s,h,kw=self.inputs()
        with self.assertRaisesRegex(ValueError,'SOURCE_BOUND_RANGE'):facts(r,s,h,source_manifest=kw['source_manifest'])
        kw['range_review']['sources'][0]['sha256']='2'*64
        with self.assertRaisesRegex(ValueError,'SOURCE_SHA'):facts(r,s,h,**kw)

    def test_dedicated_profile_still_requires_explicit_identity_join(self):
        r,s,h,kw=self.inputs()
        r['actual_deployment_by_rank']=r.pop('configuration')
        self.assertEqual(facts(r,s,h,**kw)['deployment_parameters']['max_num_seqs'],1)
        for field in ('profile','implementation_sha256','configured_mechanisms'):
            bad=copy.deepcopy(r);bad.pop(field)
            with self.assertRaisesRegex(ValueError,'RECEIPT_JOIN'):facts(bad,s,h,**kw)
        r['actual_deployment_by_rank'].pop()
        with self.assertRaisesRegex(ValueError,'ALL_RANK_CONFIGURATION'):facts(r,s,h,**kw)

    def test_rank_model_software_drift_refused(self):
        for defect,code in [('rank','ALL_RANK_CONFIGURATION'),('model','MODEL_DRIFT'),
                            ('software','WORKER_SOFTWARE'),('deployment','RANK_DEPLOYMENT')]:
            with self.subTest(defect=defect):
                r,s,h,kw=self.inputs()
                if defect=='rank':r['configuration'].pop()
                if defect=='model':h['model_files']['config.json']='0'*64
                if defect=='software':s['worker_identity'][1]['vllm_version']='different'
                if defect=='deployment':r['configuration'][1]['deployment']['max_num_seqs']=8
                with self.assertRaisesRegex(ValueError,code):facts(r,s,h,**kw)

    def test_formal_policy_preserved_and_test_workload_compared(self):
        r,s,h,kw=self.inputs();r['profile']=s['profile']='text_1024_tokens4';s['sampling']={'max_tokens':4}
        actual=dict(max_context=1024,max_tokens=1022,max_num_seqs=1,single_chunk=False,image_grid=None)
        cap=dict(mechanism='m.v',registration_sha256='f'*64,range=actual,mode='PRODUCT_REGISTERED',product_qualified=True)
        s['product_capabilities']=[copy.deepcopy(cap),copy.deepcopy(cap)]
        out=facts(r,s,h,**kw)
        self.assertEqual(out['range']['max_tokens'],4)
        self.assertEqual(out['range_source']['service_admission_range_observed'],actual)
        self.assertEqual(s['product_capabilities'][0]['range'],actual)
        s['sampling']['max_tokens']=6
        with self.assertRaisesRegex(ValueError,'WORKLOAD_OR_SERVICE_CHANGED'):facts(r,s,h,**kw)
