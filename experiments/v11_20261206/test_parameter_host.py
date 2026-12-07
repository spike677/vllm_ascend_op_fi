import unittest
from unittest.mock import patch
from test_foundation_control import FoundationBackend

class Backend(FoundationBackend):
    async def rpc(self,action,payload):
        if action=='parameter_contract_probe':
            self.calls.append(action)
            from fault_injection.b3.foundation_binding import mac
            assert payload['mac']==mac(payload['statement']) and self.paused
            if self.clean_timeout:raise TimeoutError('probe timeout')
            return [dict(rank=r,ok=not(self.one_reject and r==1),value=dict(live_parameter_mutation_recovery_tested=False)) for r in self.members]
        if action=='audit' and self.audit_unknown and 'parameter_contract_probe' in self.calls:return []
        return await super().rpc(action,payload)

class ParameterHostTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        p=patch.dict('os.environ',{'DCAT_V11_HOST_ATTESTATION_KEY':'a'*64});p.start();self.addCleanup(p.stop)
    async def test_probe_and_refusals_resume_only_own_verified_idle_group(self):
        for failure in (None,'clean_timeout','one_reject'):
            b=Backend();c=b.control()
            if failure:setattr(b,failure,True)
            result=await c.command('parameter_contract_probe')
            self.assertEqual(result['exit_code'],4 if failure else 0,result)
            self.assertEqual(b.resumes,1);self.assertFalse(b.paused)
            self.assertNotIn('enable',b.calls)
    async def test_foreign_pause_or_unknown_audit_never_resumed(self):
        b=Backend();b.other_pause=True;c=b.control()
        self.assertEqual((await c.command('parameter_contract_probe'))['exit_code'],4)
        self.assertEqual(b.resumes,0)
        b=Backend();b.clean_timeout=True;b.audit_unknown=True;c=b.control()
        self.assertEqual((await c.command('parameter_contract_probe'))['exit_code'],5)
        self.assertEqual(b.resumes,0);self.assertTrue(c.gate.quarantined)

if __name__=='__main__':unittest.main()
