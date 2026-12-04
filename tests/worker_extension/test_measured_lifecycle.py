import unittest
from copy import deepcopy
from unittest.mock import Mock
from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import MEASURED,AUTO
from test_product_review import receipt

class MeasuredLifecycle(unittest.TestCase):
    def client(self):
        c=ProductClient(Mock(),FaultConfig(18,'api_half'),profile='norm',operator='trusted',run_canary=Mock(),drain=Mock())
        c.members=[dict(rank=0),dict(rank=1)];c.clients=[Mock(),Mock()]
        c._binding=Mock(return_value=[dict(rank=i,mode='PRODUCT_ACCEPTANCE_ONLY',recovery_protocol=MEASURED) for i in (0,1)])
        c._all=Mock();c._collect_status=Mock();return c
    def test_trusted_profile_no_implicit_canary_and_complete_lifecycle(self):
        c=self.client();c.enable();self.assertTrue(c.enabled);self.assertEqual(c.recovery_protocol,MEASURED)
        c.run_canary.assert_not_called();self.assertIsNone(c.canary_evidence)
        self.assertEqual([x.args[0] for x in c._all.call_args_list],['prepare','register','check','enable'])
        scope=receipt()['scopes'][0];r=scope['disable'];c.requests=[deepcopy(x['result']) for x in scope['requests']]
        c._all=Mock(side_effect=lambda action:r['cleanup'][action]);c._binding.reset_mock()
        c.disable();c.run_canary.assert_not_called();c._binding.assert_not_called()
        self.assertTrue(c.recovery['restored']);self.assertIsNone(c.recovery['canary_exact'])
        self.assertTrue(c.recovery['measurement_required_for_registration'])
        c.detach();self.assertFalse(c.bound)
    def test_mixed_rank_protocol_never_enables_or_runs_canary(self):
        c=self.client();c._binding.return_value[1]['recovery_protocol']=AUTO
        attached=c._binding.return_value
        c._binding.side_effect=lambda action,**kw: attached if action=='attach' else [dict(rank=i,status='PRODUCT_BINDING_ROLLED_BACK',resources_zero=True) for i in (0,1)]
        for client in c.clients:client.snapshot.return_value=dict(attachment=None,ownership_retained=False)
        with self.assertRaisesRegex(ValueError,'PROTOCOL_RANK_MISMATCH'):c.enable()
        self.assertFalse(c.enabled);c.run_canary.assert_not_called();c._all.assert_not_called()
        self.assertFalse(c.bound);self.assertTrue(c.recovery['resources_zero'])
    def test_failed_byte_or_resource_proof_still_quarantines(self):
        for corrupt in ('bytes','resources'):
            c=self.client();c.recovery_protocol=MEASURED;c.bound=True;c.enabled=True
            scope=receipt()['scopes'][0];r=scope['disable'];c.requests=[deepcopy(x['result']) for x in scope['requests']]
            if corrupt=='bytes':c.requests[0]['ranks'][0]['bytes_restored']=False
            else:r['cleanup']['unregister'][0]['response']['provider_state']['leases']=1
            c._all=Mock(side_effect=lambda action:r['cleanup'][action])
            with self.assertRaisesRegex(RuntimeError,'RECOVERY_NOT_PROVEN'):c.disable()
            self.assertFalse(c.recovery['restored']);self.assertFalse(c.readiness()['ready'])
            c.run_canary.assert_not_called()
