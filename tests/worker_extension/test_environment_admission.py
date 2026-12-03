import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from demoncat.runtime.vllm_ascend.worker_extension import environment_admission as a


class Layer:
    def forward(self, x):
        raise AssertionError('The observer must never call the target')


class RenamedLayer:
    def implementation(self, x):
        raise AssertionError('Do not execute a reviewed target')
    forward = implementation


class EnvironmentAdmission(unittest.TestCase):
    def setUp(self):
        self.layer = Layer()
        self.worker = SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace(
            named_modules=lambda: iter([('norm', self.layer)]))))
        self.target = dict(root='model', module_path='norm', attribute='forward')
        self.target['expected'] = a.observe_callable(self.worker, self.target)
        self.spec = dict(reviewed=True, targets=[self.target], constraints={'tp':2,'eager':True}, native_roles=[])
        self.env = dict(hardware_device_name='Ascend910B4',driver='25.5',firmware='7.8',
                        vllm='0.26',cann='9.1.0',torch='2.10',torch_npu='2.10',tp=2,eager=True)

    def test_b3_driver_firmware_differences_do_not_refuse_reviewed_target(self):
        actual = dict(self.env, hardware_device_name='Ascend910B3',driver='26.1.0',firmware='9.0.0.6.200')
        result = a.decision(self.worker,'18.api_half',self.env,actual,self.env.keys(),self.spec,{}, {})
        self.assertEqual(result['environment_status'],'UNVERIFIED_ENVIRONMENT')
        self.assertEqual(result['environment_message'],'未验证环境')
        self.assertEqual(result['chip_model'],'Ascend910B3')
        self.assertEqual(set(result['environment_differences']),{'hardware_device_name','driver','firmware'})
        self.assertEqual(result['applicability'],'AVAILABLE')
        self.assertFalse(result['qualification_granted'])

    def test_v030_different_source_and_native_abi_only_refuse_affected_mechanism(self):
        actual = dict(self.env, hardware_device_name='Ascend910B3',driver='26.1.0',firmware='9.0.0.6.200',vllm='0.30',cann='9.2.1')
        ordinary = a.decision(self.worker,'reviewed.unchanged',self.env,actual,self.env.keys(),self.spec,{}, {})
        self.assertTrue(ordinary['technical']['applicable'])
        changed = copy.deepcopy(self.spec); changed['targets'][0]['expected']['source_sha256']='0'*64
        result = a.decision(self.worker,'unreviewed.source',self.env,actual,self.env.keys(),changed,{}, {})
        self.assertFalse(result['technical']['applicable'])
        native = dict(self.spec,native_roles=['postwrite'],native_abi={'postwrite':{k:self.env[k] for k in ('cann','torch','torch_npu')}})
        with patch.object(Path,'read_bytes',side_effect=AssertionError('must not read mismatched Native')):
            # Stub target inspection only; native access must not occur after ABI refusal.
            with patch.object(a,'observe_callable',return_value=self.target['expected']):
                result=a.decision(self.worker,'native.site',self.env,actual,self.env.keys(),native,{'postwrite':'bad'}, {})
        self.assertIn('NATIVE_CANN_OR_ABI_MISMATCH:postwrite',result['technical']['reasons'])

    def test_target_missing_signature_wrapper_and_unsafe_parallel_are_refused(self):
        for change in ('missing','signature','wrapper','parallel'):
            spec=copy.deepcopy(self.spec);actual=dict(self.env)
            with self.subTest(change=change):
                if change=='missing':spec['targets'][0]['module_path']='absent'
                if change=='signature':spec['targets'][0]['expected']['signature']='(x, other)'
                if change=='parallel':actual['tp']=8
                if change=='wrapper':self.layer.forward=lambda x:x
                self.assertFalse(a.decision(self.worker,'site',self.env,actual,self.env.keys(),spec,{}, {})['technical']['applicable'])
                self.layer.__dict__.pop('forward',None)

    def test_no_missing_review_or_identity_can_claim_qualification(self):
        result=a.decision(self.worker,'site',self.env,self.env,self.env.keys(),None,{}, {})
        self.assertFalse(result['qualification_granted']);self.assertEqual(result['applicability'],'NOT_APPLICABLE')
        actual=dict(self.env,firmware=None)
        self.assertFalse(a.environment_report(self.env,actual,self.env.keys())['qualification_granted'])

    def test_exact_combination_still_requires_technical_proof(self):
        result=a.decision(self.worker,'18.api_half',self.env,self.env,self.env.keys(),self.spec,{}, {})
        self.assertTrue(result['qualification_granted'])
        self.assertEqual(result['environment_status'],'VERIFIED_ENVIRONMENT')

    def test_class_alias_checks_same_attribute_not_function_spelling(self):
        self.layer=RenamedLayer()
        self.worker.model_runner.model.named_modules=lambda:iter([('norm',self.layer)])
        observed=a.observe_callable(self.worker,self.target)
        self.assertTrue(observed['qualname'].endswith('RenamedLayer.implementation'))
        import types
        self.layer.forward=types.MethodType(Layer.forward,self.layer)
        with self.assertRaisesRegex(ValueError,'INSTANCE_WRAPPER'):
            a.observe_callable(self.worker,self.target)
