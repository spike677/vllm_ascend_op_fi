import unittest
from dcatpfi_tools.b3_recovery_policy import select
from dcatpfi_tools.b3_recovery_ladder import recover
from test_recovery_ladder import Actions

class DeploymentRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def test_default_profile_and_override(self):
        self.assertFalse(select()['automatic_rebuild'])
        self.assertFalse(select({'recovery_policy_default':'state_reset_only'})['automatic_rebuild'])
        self.assertTrue(select({'recovery_policy_default':'rebuild_once'})['automatic_rebuild'])
        self.assertFalse(select({'recovery_policy_default':'rebuild_once'},{'recovery_policy':'state_reset_only'})['automatic_rebuild'])
        with self.assertRaises(ValueError):select({'recovery_policy_default':'guess'})
    async def test_live_deployment_never_restarts_and_lists_every_worker(self):
        a=Actions();events=[]
        async def isolate():a.calls.append('isolate');return {'isolated':True}
        async def record(row):events.append(row)
        a.isolate_instance=isolate
        r=await recover(a,(2,4,6,8),{str(i):'old' for i in (2,4,6,8)},record=record)
        self.assertEqual(a.calls,['isolate']);self.assertFalse(r['automatic_restart_performed'])
        self.assertEqual([w['rank'] for w in r['workers']],[2,4,6,8])
        self.assertEqual(r['recovery_mode'],'OPERATOR_RESTART_REQUIRED')
    async def test_correctable_cleanup_still_works_without_restart(self):
        a=Actions();a.cause='ACTIVE_REQUESTS'
        async def record(row):pass
        r=await recover(a,(2,4,6,8),{str(i):'old' for i in (2,4,6,8)},record=record,policy='state_reset_only')
        self.assertTrue(r['recovered']);self.assertEqual(a.calls,[])
    async def test_missing_isolation_cannot_be_claimed_as_success(self):
        a=Actions()
        async def record(row):pass
        r=await recover(a,(2,4,6,8),{str(i):'old' for i in (2,4,6,8)},record=record)
        self.assertFalse(r['instance_isolated']);self.assertFalse(r['recovered']);self.assertEqual(a.calls,[])
