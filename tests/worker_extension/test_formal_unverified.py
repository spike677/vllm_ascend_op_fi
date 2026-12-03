import copy
from types import SimpleNamespace
from unittest.mock import patch
from test_formal_registration import FormalRegistration
from test_environment_admission import Layer
from demoncat.runtime.vllm_ascend.worker_extension import formal_registration as f
from demoncat.runtime.vllm_ascend.worker_extension import environment_admission as a
from dcatpfi_tools.records import digest


class FormalUnverified(FormalRegistration):
    def make_v2(self):
        layer=Layer();self.worker.model_runner.model=SimpleNamespace(named_modules=lambda:iter([('norm',layer)]))
        target=dict(root='model',module_path='norm',attribute='forward')
        target['expected']=a.observe_callable(self.worker,target)
        self.doc['schema']='dcat.product.formal_l3.v2'
        self.doc['technical_review']={'18.api_half':dict(reviewed=True,review_sha256='a'*64,
            targets=[target],constraints={'tp':2,'eager':True},native_roles=[],native_abi={})}

    def test_unverified_can_admit_but_never_qualifies_or_mutates_registry(self):
        self.make_v2();before=copy.deepcopy(self.doc)
        self.env.update(hardware_device_name='Ascend910B3',driver='26.1.0',firmware='9.0.0.6.200',
            cann='9.1.0',quant_model_description_sha256='d3725f719225567a6cd0fd3e340860082e36c3643dfe0f32d64e3172547bf793')
        self.env['safetensors_index_sha256']={'quant_model_weights.safetensors.index.json':'512d41c5403b1fe0a65861ffe70da9a84a1e93a534e132fd31a01fdc32844ae9'}
        self.install();row=f.registered_for(self.worker,'18.api_half')
        self.assertFalse(row['qualification_granted'])
        self.assertEqual(row['environment_admission']['environment_status'],'UNVERIFIED_ENVIRONMENT')
        self.assertEqual(self.doc,before)
        token=row['record_sha256'];self.env['driver']='another'
        with self.assertRaisesRegex(RuntimeError,'record_sha256'):
            f.registered_for(self.worker,'18.api_half',expected_sha=token)
        self.assertNotEqual(token,f.registered_for(self.worker,'18.api_half')['record_sha256'])

    def test_unrelated_native_missing_does_not_refuse_norm_install(self):
        self.make_v2();self.native={}
        self.install();self.assertTrue(f.registered_for(self.worker,'18.api_half')['qualification_granted'])

    def test_one_unreviewed_source_does_not_refuse_another_mechanism(self):
        self.make_v2()
        other=copy.deepcopy(self.doc['records'][0]);other['l3']['mechanism']='18.variance_under4'
        other['l3'].pop('registration_sha256');other['l3']['registration_sha256']=digest(other['l3'])
        self.doc['records'].append(other)
        bad=copy.deepcopy(self.doc['technical_review']['18.api_half'])
        bad['targets'][0]['expected']['source_sha256']='0'*64
        self.doc['technical_review']['18.variance_under4']=bad
        self.env.update(vllm='0.30',cann='9.2.1')
        self.install();self.assertFalse(f.registered_for(self.worker,'18.api_half')['qualification_granted'])
        with self.assertRaisesRegex(RuntimeError,'MECHANISM_NOT_APPLICABLE'):
            f.registered_for(self.worker,'18.variance_under4')
        report=f.environment_assessment(self.worker,'18.variance_under4')
        self.assertEqual(report['applicability'],'NOT_APPLICABLE')

    def test_v2_review_rejects_unpinned_sources_and_missing_mechanism(self):
        self.make_v2()
        for kind in ('missing','sha','review'):
            doc=copy.deepcopy(self.doc)
            if kind=='missing':doc['technical_review']={}
            if kind=='sha':doc['technical_review']['18.api_half']['targets'][0]['expected']['source_sha256']='short'
            if kind=='review':doc['technical_review']['18.api_half']['reviewed']=False
            with self.subTest(kind=kind),self.assertRaises(ValueError):f.validate(doc)
