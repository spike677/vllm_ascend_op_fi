import hashlib,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
import formal_probe
from tools.compile_formal_registry import runtime_identity
from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import RUNTIME_PACKAGES

class FormalProbe(unittest.TestCase):
    def test_window_review_requires_observed_no_permit_cleanup_on_every_rank(self):
        import copy
        from review_r7_window import formal_audits
        rows=[dict(rank=r,mode='PRODUCT_REGISTERED',permit_present=False,registry_sha256='a'*64) for r in (0,1)]
        report=dict(formal_before=rows,formal_negatives=rows,configured_mechanisms=['example'],effect_cleanup=rows)
        self.assertEqual(formal_audits(report),'a'*64)
        for issue in ('missing','rank','permit','sha'):
            bad=copy.deepcopy(report)
            if issue=='missing':bad.pop('effect_cleanup')
            elif issue=='rank':bad['effect_cleanup']=bad['effect_cleanup'][:1]
            elif issue=='permit':bad['effect_cleanup'][1]['permit_present']=True
            else:bad['effect_cleanup']=[dict(r,registry_sha256='b'*64) for r in rows]
            with self.subTest(issue=issue),self.assertRaises(ValueError):formal_audits(bad)

    def test_formal_failure_cleanup_never_removes_absent_permit(self):
        from tools.effect_failure_guard import recover
        rows=[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)]
        audits=[dict(rank=r,mode='PRODUCT_REGISTERED',permit_present=False,registry_sha256='a'*64) for r in (0,1)]
        def suite(action):return audits if action=='formal_audit' else rows
        def boot(*args,**kwargs):raise AssertionError('No permit RPC expected')
        with tempfile.TemporaryDirectory() as d,patch('tools.effect_failure_guard.canary_capture',return_value={'workers':[]}), \
             patch('tools.effect_failure_guard.same_observation',return_value={'status':'PASSED'}):
            args=dict(suite=suite,boot=boot,service=NS(checkpoint=lambda name:{}),send_canary=lambda:None,
                canary_reference={'workers':[]},root=Path(d),index=0,formal=True)
            self.assertTrue(recover(**args)['sha256'])
            audits[1]['permit_present']=True;args['index']=1
            with self.assertRaisesRegex(ValueError,'FORMAL_NO_PERMIT'):recover(**args)

    def test_negative_catches_only_expected_product_refusal(self):
        from demoncat.runtime.vllm_ascend.worker_extension.serving_context import ContextRefused
        target='demoncat.runtime.vllm_ascend.worker_extension.formal_registration.registered_for'
        with patch.object(formal_probe,'audit',return_value=dict(rank=0,permit_present=False)):
            with patch(target,side_effect=ContextRefused('PRODUCT_COMBINATION_NOT_REGISTERED')) as query:
                result=formal_probe.negatives(NS(rank=0))
                self.assertEqual(len(result['negatives']),3);self.assertEqual(query.call_count,3)
                self.assertTrue(all(r['rejected'] for r in result['negatives']))
            with patch(target,side_effect=ContextRefused('FORMAL_IMPLEMENTATION_MISMATCH')):
                with self.assertRaisesRegex(ContextRefused,'IMPLEMENTATION_MISMATCH'):formal_probe.negatives(NS(rank=0))
            with patch(target,return_value={}):
                with self.assertRaisesRegex(ValueError,'NOT_REJECTED'):formal_probe.negatives(NS(rank=0))

    def test_live_boards_and_device_are_required(self):
        board=b'Software Version: 25.5\nFirmware Version: 7.8\nProduct Name: BOARD\n'
        response=NS(stdout=board,stderr=b'',check_returncode=lambda:None)
        with patch('fault_injection.environment._live_soc',return_value=(dict(logical_device=1),'INITIALIZED_TORCH_NPU_DEVICE_QUERY')),patch.object(formal_probe.subprocess,'run',return_value=response) as run:
            r=formal_probe.host_identity(NS(rank=1))
            self.assertEqual(r['driver'],'25.5');self.assertEqual(r['hardware_logical_device'],1)
            self.assertEqual(run.call_count,2);self.assertEqual(r['source'],'LIVE_TRUSTED_HOST_PROBE')
        with patch('fault_injection.environment._live_soc',return_value=(None,'BACKEND_NOT_INITIALIZED_NO_QUERY')):
            with self.assertRaisesRegex(ValueError,'LIVE_LOGICAL'):formal_probe.host_identity(NS(rank=0))

    def test_wheel_identity_includes_all_runtime_packages(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'one.whl'
            with zipfile.ZipFile(a,'w') as z:
                for name in RUNTIME_PACKAGES:z.writestr(name.replace('.','/')+'/__init__.py',b'# runtime\n')
            first=runtime_identity(d)
            with zipfile.ZipFile(a,'a') as z:z.writestr('dcatpfi_tools/metadata.json',b'{}')
            self.assertNotEqual(first,runtime_identity(d))
            with zipfile.ZipFile(Path(d)/'duplicate.whl','w') as z:z.writestr('dcatpfi_tools/__init__.py',b'# runtime\n')
            with self.assertRaisesRegex(ValueError,'DUPLICATE_INSTALLED'):runtime_identity(d)
