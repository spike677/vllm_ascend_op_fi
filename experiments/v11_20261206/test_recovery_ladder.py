import unittest
from dcatpfi_tools.b3_recovery_ladder import recover


def proof():
    return dict(workers=[dict(rank=r, disarmed=True, events_settled=True,
        rollback_exact=True, request_state_resolved=True) for r in (2, 4, 6, 8)],
        fresh_request=True, function_check_passed=True, persistent_errors_absent=True)


class Actions:
    def __init__(self):
        self.cleaned=0; self.calls=[]; self.good=False; self.cause=None
        self.new_boot=True; self.complete=True
    async def cleanup(self):
        self.cleaned += 1
        return proof() if self.good or self.cause and self.cleaned==2 else dict(
            error='first', correctable_cause=self.cause, cause_evidence={'running':1})
    async def drain_active_requests(self, **kw): return dict(drained=True)
    async def rebuild_instance(self):
        self.calls.append('rebuild')
        return dict(old_instance_stopped=True, all_groups_recreated=True)
    async def bind_all(self):
        return dict(all_bound=True, boot_ids={str(r):('new' if self.new_boot else 'old')+str(r) for r in (2,4,6,8)})
    async def fixed_warmup(self): return dict(completed=True)
    async def function_check(self):
        p=proof()
        if not self.complete: p['workers'].pop()
        return p
    async def pause_instance(self): return dict(paused=True)


class RecoveryLadderTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, a):
        journal=[]
        async def record(e): journal.append(e)
        r=await recover(a, (2,4,6,8), {str(i):'old'+str(i) for i in (2,4,6,8)}, record=record, policy="rebuild_once")
        self.assertEqual(r['events'], journal)
        return r
    async def test_unknown_failure_rebuilds_once(self):
        a=Actions(); r=await self.run_case(a)
        self.assertEqual(a.cleaned,1); self.assertEqual(a.calls,['rebuild'])
        self.assertEqual(r['recovery_mode'],'SERVICE_REBUILD')
        self.assertEqual(r['first_failure']['error'],'first')
    async def test_known_cause_gets_one_corrected_retry(self):
        a=Actions(); a.cause='ACTIVE_REQUESTS'; r=await self.run_case(a)
        self.assertEqual(a.cleaned,2); self.assertEqual(a.calls,[]); self.assertTrue(r['recovered'])
    async def test_missing_worker_or_reused_identity_pauses(self):
        for attr in ('complete','new_boot'):
            a=Actions(); setattr(a,attr,False); r=await self.run_case(a)
            self.assertFalse(r['recovered']); self.assertTrue(r['instance_paused'])
            self.assertEqual(a.calls,['rebuild'])
    async def test_clean_success_never_rebuilds(self):
        a=Actions(); a.good=True; r=await self.run_case(a)
        self.assertEqual(r['recovery_mode'],'CLEAN_ROLLBACK'); self.assertEqual(a.calls,[])
