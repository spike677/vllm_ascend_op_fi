import asyncio
import unittest
from unittest.mock import patch
from dcatpfi_tools.b3_contract_control import ContractControl
from test_verified_control import Backend
from fault_injection.b3.environment import fingerprint


class FoundationBackend(Backend):
    def __init__(self):
        super().__init__()
        self.one_reject = False
        self.clean_timeout = False
        self.audit_unknown = False
        self.stale = False
        self.binding_refused = False

    async def rpc(self, action, payload):
        if action == 'foundation_report':
            self.calls.append(action)
            values = [dict(boot_id='stale' if self.stale and r == 1 else str(r),
                members=list(self.members), complete=True, dropped=0, method_identity_current=True,
                deployment_sha256='a'*64, originals={'source': 'b'*64}, source_sha256={'runtime': 'c'*64}) for r in self.members]
            return [dict(ok=True, rank=r, value=dict(v, sha256=fingerprint(v))) for r,v in zip(self.members,values)]
        if action == 'foundation_idle_clean':
            self.calls.append(action)
            if self.clean_timeout:
                raise TimeoutError('idle clean timed out')
            return [dict(ok=not (self.one_reject and r == 1), rank=r, value=dict(
                mutation_recovery_tested=False, standard_clean={'restored':True},audit=self.audit())) for r in self.members]
        if action == 'foundation_finalize':
            self.calls.append(action)
            from fault_injection.b3.foundation_binding import mac
            if payload['mac'] != mac(payload['statement']):raise ValueError('invalid host statement')
            return [dict(ok=not self.binding_refused,rank=r,code='ACTUAL_BINDING_REFUSAL' if self.binding_refused else None,
                         value=dict(foundation={'status':'UNKNOWN' if self.binding_refused else 'PASS'})) for r in self.members]
        if action == 'audit' and self.audit_unknown and 'foundation_idle_clean' in self.calls:
            return []
        return await super().rpc(action, payload)

    def control(self):
        return ContractControl(self.rpc, self.pause, self.resume, members=self.members, validation=self)


class HostFoundationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        p=patch.dict('os.environ',{'DCAT_V11_HOST_ATTESTATION_KEY':'a'*64});p.start();self.addCleanup(p.stop)
    async def test_success_drains_business_then_owns_and_resumes_pause(self):
        b = FoundationBackend(); c = b.control(); entered=asyncio.Event(); finish=asyncio.Event()
        async def business():
            async with c.gate.request():
                entered.set(); await finish.wait()
        task = asyncio.create_task(business()); await entered.wait()
        probe = asyncio.create_task(c.command('foundation_check'))
        await asyncio.sleep(0)
        self.assertNotIn('pause', b.calls)
        finish.set(); await task
        result = await probe
        self.assertEqual(result['exit_code'], 0, result)
        self.assertTrue(result['own_pause_resumed'])
        self.assertTrue(result['binding_granted'])
        self.assertFalse(result['qualification_granted'])
        self.assertEqual(b.resumes, 1)
        self.assertNotIn('enable', b.calls)
        async with c.gate.request():
            self.assertEqual(c.gate.inflight, 1)

    async def test_single_rank_refusal_or_timeout_resumes_only_with_all_rank_zero(self):
        for field in ('one_reject','clean_timeout'):
            b=FoundationBackend();setattr(b,field,True);c=b.control()
            result=await c.command('foundation_check')
            self.assertEqual(result['exit_code'],4,result)
            self.assertEqual(b.resumes,1)
            self.assertFalse(c.gate.quarantined)

    async def test_unknown_state_keeps_own_pause_and_isolates(self):
        b=FoundationBackend();b.clean_timeout=True;b.audit_unknown=True;c=b.control()
        result=await c.command('foundation_check')
        self.assertEqual(result['exit_code'],5)
        self.assertTrue(b.paused);self.assertEqual(b.resumes,0)
        self.assertTrue(result['recovery_required'])
        self.assertEqual(result['next_action'],'restart_dedicated_service')
        with self.assertRaisesRegex(RuntimeError,'ISOLATED'):
            async with c.gate.request():pass

    async def test_foreign_pause_and_stale_worker_never_clean_or_resume(self):
        for field in ('other_pause','stale'):
            b=FoundationBackend();setattr(b,field,True);c=b.control()
            result=await c.command('foundation_check')
            self.assertEqual(result['exit_code'],4,result)
            self.assertNotIn('foundation_idle_clean',b.calls)
            self.assertEqual(b.resumes,0)

    async def test_no_owner_or_pass_overrides_and_old_enable_still_delegated(self):
        b=FoundationBackend();c=b.control()
        result=await c.command('foundation_check',{'PASS':True})
        self.assertEqual(result['exit_code'],4);self.assertEqual(b.calls,[])
        self.assertEqual((await c.command('enable',{'name':'n0','owner':'new'}))['exit_code'],0)
        self.assertEqual((await c.command('foundation_check'))['exit_code'],4)
        self.assertEqual(b.owner,'new')

    async def test_binding_refusal_after_resume_preserves_rank_replies_and_service(self):
        b=FoundationBackend();b.binding_refused=True;c=b.control()
        result=await c.command('foundation_check')
        self.assertEqual(result['exit_code'],4)
        self.assertTrue(result['service_healthy'])
        self.assertEqual([r['code'] for r in result['foundation_binding_replies']],['ACTUAL_BINDING_REFUSAL']*2)
        self.assertEqual(b.resumes,1)
        self.assertFalse(b.paused)


if __name__ == '__main__':
    unittest.main()
