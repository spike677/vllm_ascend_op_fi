import asyncio
import copy
import unittest
from dcatpfi_tools.b3_verified_control import VerifiedControl
from dcatpfi_tools.b3_control import OtherControllerPaused


class Backend:
    def __init__(self):
        self.members = (0, 1); self.owner = None; self.generation = 0
        self.measurement = False; self.fault_ran = False
        self.zero = False; self.consumer = True; self.cleanup_fails = False
        self.restore_differs = False; self.timeout = False; self.other_pause = False
        self.calls = []; self.paused = False; self.resumes = 0

    def audit(self):
        return dict(owner=self.owner, recovery_required=False, active_hooks=int(self.owner is not None),
            kv_leases=0, method_pins=0, snapshots=0, native_regions=0, hccl_state=0, hccl_buffer_bytes=0, pending=0)

    def status(self, rank):
        hit = int(self.fault_ran and not self.zero)
        return dict(owner=self.owner, generation=self.generation, recipe_sha256='digest',
            measurement=self.measurement, requests=['cmpl-probe-0'] if self.fault_ran else [],
            targets=[dict(name='site', applied=hit, consumed=hit * int(self.consumer or rank == 0), failed=0)],
            vocabulary_guards={}, audit=self.audit(), failure=None)

    async def pause(self):
        self.calls.append('pause')
        if self.other_pause:
            raise OtherControllerPaused('OTHER_CONTROLLER')
        self.paused = True

    async def resume(self):
        self.paused = False; self.resumes += 1

    async def rpc(self, action, payload):
        self.calls.append(action)
        if action == 'enable':
            self.owner = payload['owner']; self.generation = payload['generation']; self.fault_ran = False
        if action == 'clean' and not self.cleanup_fails:
            self.owner = None
        if action == 'measurement':
            self.measurement = payload['enabled']
        result = []
        for rank in self.members:
            if action == 'bootstrap':
                value = dict(mode='daily', boot_id=str(rank), recipes={
                    'n' + str(i): dict(supported=True, recipe={'kind': 'transient', 'handler': 'gain256'},
                        recipe_sha256='digest') for i in range(67)})
            elif action in ('status', 'enable'):
                value = self.status(rank)
            elif action == 'audit':
                value = self.audit()
            elif action == 'frames':
                s = self.status(rank)['targets'][0]
                value = dict(complete=True, dropped=0, next_cursor=None, count_columns=['applied', 'consumed', 'failed'],
                    frames=[dict(rank=rank, owner=self.owner, generation=self.generation, recipe_sha256='digest',
                        sequence=1, scheduled={'cmpl-probe-0': 8}, failure=None,
                        target_count_delta=[[s[k] for k in ('applied', 'consumed', 'failed')]])])
            else:
                value = {}
            row = dict(rank=rank, ok=not (action == 'clean' and self.cleanup_fails), value=value)
            if 'contract' in payload:
                c = payload['contract']
                row['contract'] = dict(call_id=c['call_id'], mode='daily', recipe_sha256='digest', boot_id=str(rank))
            result.append(row)
        return result

    def plan(self, name):
        return dict(timeout_seconds=.05, manifest_sha256='manifest')

    async def run(self, phase, plan, control):
        assert control.gate.closing and control.gate.inflight == 0
        assert not self.paused
        self.calls.append(phase)
        if phase == 'fault':
            self.fault_ran = True
            if self.timeout:
                await asyncio.sleep(2)
        return dict(output_sha256='changed' if phase == 'fault' or phase == 'restored' and self.restore_differs else 'baseline',
                    request_ids=['cmpl-probe-0'], nonfinite=False)

    def control(self):
        return VerifiedControl(self.rpc, self.pause, self.resume, members=self.members, validation=self)


class VerifiedControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_success_keeps_injection_and_restores_measurement(self):
        b = Backend(); c = b.control()
        result = await c.command('enable', dict(name='n0', owner='new'))
        self.assertEqual(result['exit_code'], 0, result)
        self.assertEqual(result['verification']['status'], 'HIT_AND_CONSUMER_PROVEN')
        self.assertEqual(b.owner, 'new'); self.assertFalse(b.measurement)
        self.assertEqual(b.calls.count('fault'), 1); self.assertNotIn('restored', b.calls)
        async with c.gate.request():
            self.assertEqual(c.gate.inflight, 1)

    async def test_zero_hit_or_one_rank_no_consumer_cleans_and_restores(self):
        for key, value in (('zero', True), ('consumer', False)):
            b = Backend(); setattr(b, key, value); c = b.control()
            result = await c.command('enable', dict(name='n0', owner='new'))
            self.assertEqual(result['exit_code'], 4, result)
            self.assertTrue(result['automatic_clean']); self.assertTrue(result['recovery_proven'])
            self.assertIsNone(b.owner); self.assertFalse(c.gate.quarantined)
            self.assertFalse(b.measurement); self.assertEqual(b.calls.count('clean'), 1)
            self.assertIn('restored', b.calls)

    async def test_timeout_drains_before_cleanup(self):
        b = Backend(); b.timeout = True; c = b.control()
        result = await c.command('enable', dict(name='n0', owner='new'))
        self.assertEqual(result['exit_code'], 4, result)
        self.assertLess(b.calls.index('pause'), b.calls.index('clean'))
        self.assertIsNone(b.owner)

    async def test_cleanup_failure_or_restore_mismatch_isolates(self):
        for key in ('cleanup_fails', 'restore_differs'):
            b = Backend(); b.zero = True; setattr(b, key, True); c = b.control()
            result = await c.command('enable', dict(name='n0', owner='new'))
            self.assertEqual(result['exit_code'], 5, result)
            self.assertTrue(result['recovery_required']); self.assertTrue(c.gate.quarantined)
            self.assertIn('cleanup_error', result)
            with self.assertRaisesRegex(RuntimeError, 'ISOLATED'):
                async with c.gate.request():
                    pass

    async def test_foreign_pause_not_resumed(self):
        b = Backend(); b.zero = True; b.other_pause = True; c = b.control()
        result = await c.command('enable', dict(name='n0', owner='new'))
        self.assertEqual(result['exit_code'], 5)
        self.assertEqual(b.resumes, 0); self.assertNotIn('clean', b.calls)

    async def test_duplicate_enable_does_not_run_more_requests(self):
        b = Backend(); c = b.control()
        self.assertEqual((await c.command('enable', dict(name='n0', owner='new')))['exit_code'], 0)
        self.assertEqual((await c.command('enable', dict(name='n0', owner='other')))['exit_code'], 4)
        self.assertEqual(b.calls.count('baseline'), 1)
        self.assertEqual(b.owner, 'new')


if __name__ == '__main__':
    unittest.main()
