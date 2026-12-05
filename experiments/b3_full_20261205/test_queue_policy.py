import tempfile
import unittest
from pathlib import Path
from queue_policy import Timing, hang_reason, safe_cleanup, Checkpoints, rejected_without_state, ControllerHeartbeat
from queue_policy import target_counts_valid,review_passes,completion_state
import copy


class QueueTests(unittest.TestCase):
    def test_boundary_stop_and_restart_do_not_claim_completion(self):
        plan=[dict(name=n) for n in ('a','b','c')]
        checkpoints={'a':dict(status='COMPLETE')}
        state=completion_state(plan,checkpoints)
        self.assertEqual(state,dict(phase='PAUSED_AT_ITEM_BOUNDARY',completed=['a'],remaining=['b','c']))
        checkpoints['b']=dict(status='PAUSED')
        self.assertEqual(completion_state(plan,checkpoints)['remaining'],['b','c'])
        checkpoints.update({n:dict(status='COMPLETE') for n in ('b','c')})
        self.assertEqual(completion_state(plan,checkpoints),dict(phase='COMPLETED',completed=['a','b','c'],remaining=[]))
        for bad in ([],[dict(name='a'),dict(name='a')]):
            with self.assertRaisesRegex(ValueError,'UNIQUE_NONEMPTY_PLAN'):
                completion_state(bad,checkpoints)

    def test_review_requires_clean_all_ranks_and_guarded_zero_writer(self):
        row=dict(targets=[dict(name='head',applied=0,consumed=4,failed=0)],failure=None,
                 recipe=dict(handler='vocabulary_zero'),vocabulary_guards={'head':'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'})
        self.assertTrue(target_counts_valid(row))
        bad=copy.deepcopy(row);bad['recipe']['handler']='weight_requant';self.assertFalse(target_counts_valid(bad))
        bad=copy.deepcopy(row);bad['vocabulary_guards']={};self.assertFalse(target_counts_valid(bad))
        checks=[dict(restored=True,answer_changed=True,nonfinite=False)]
        counts=[dict(rank=r,passed=True,applied=1-r) for r in (0,1)]
        audit=[dict(rank=r,clean=True,recovery_required=False) for r in (0,1)]
        self.assertTrue(review_passes(checks,counts,audit,[0,1]))
        self.assertFalse(review_passes(checks,counts,audit[:1],[0,1]))
        audit[1]['clean']=False;self.assertFalse(review_passes(checks,counts,audit,[0,1]))
        audit[1]['clean']=True;counts[0]['applied']=0;self.assertFalse(review_passes(checks,counts,audit,[0,1]))

    def test_torn_heartbeat_read_does_not_reset_or_trigger_deadline(self):
        watch=ControllerHeartbeat(90,100)
        valid=b'{"heartbeat_utc":"1970-01-01T00:01:40+00:00"}'
        self.assertIsNone(watch.observe(valid,100))
        for now in (101,130,190):self.assertIsNone(watch.observe(b'{',now))
        self.assertEqual(watch.observe(None,191),'CONTROLLER_HEARTBEAT_UNREADABLE')
        self.assertEqual(watch.observe(valid,191),'CONTROLLER_HEARTBEAT_STOPPED')
        self.assertIsNone(watch.observe(b'{"heartbeat_utc":"1970-01-01T00:03:12+00:00"}',192))
        self.assertIsNone(watch.observe(b'{"heartbeat_utc":"2100-01-01T00:00:00+00:00"}',193))
        self.assertEqual(watch.last_valid,192)

    def test_refusal_needs_complete_zero_state_before_skipping_clean(self):
        receipt=dict(exit_code=4,state_unchanged=True)
        value=dict(owner=None,recovery_required=False,active_hooks=0,method_pins=0,snapshots=0,pending=0,kv_leases=0,native_regions=0)
        audit=dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=copy.deepcopy(value)) for r in (0,1)])
        self.assertTrue(rejected_without_state(receipt,audit,[0,1]))
        for key,val in (('owner','foreign'),('snapshots',1),('recovery_required',True)):
            bad=copy.deepcopy(audit);bad['ranks'][1]['value'][key]=val
            self.assertFalse(rejected_without_state(receipt,bad,[0,1]))
        self.assertFalse(rejected_without_state(receipt,dict(exit_code=0,ranks=audit['ranks'][:1]),[0,1]))
        self.assertFalse(rejected_without_state(dict(exit_code=5,state_unchanged=True),audit,[0,1]))

    def setUp(self):
        self.timing = Timing(2, {'inject': .1, 'clean': 1}, 10, {'window': 'measured'})

    def reason(self, **changes):
        values = dict(now=400, waiting=True, last_progress=399, heartbeat=399)
        values.update(changes)
        return hang_reason(self.timing, **values)

    def test_independent_hang_triggers_and_boundary(self):
        self.assertIsNone(self.reason())
        self.assertIsNone(self.reason(last_progress=100))
        self.assertEqual(self.reason(last_progress=99), 'REQUEST_PROGRESS_STOPPED')
        self.assertEqual(self.reason(heartbeat=389), 'HEARTBEAT_STOPPED')
        self.assertEqual(self.reason(capacity_wait=True, kv_usage=0), 'CAPACITY_WITHOUT_WORK')
        self.assertEqual(self.reason(capacity_wait=True, npu_idle=True), 'CAPACITY_WITHOUT_WORK')
        self.assertIsNone(self.reason(waiting=False, capacity_wait=True, kv_usage=0))
        self.assertEqual(self.reason(control='inject', control_started=398), 'CONTROL_TIMEOUT')

    def test_diagnose_then_standard_clean_then_stop_only_if_unproven(self):
        events = []
        def collect(): events.append('diagnostics'); return {}
        def clean(): events.append('clean'); return {'exit_code': 0, 'all_ranks_restored': True}
        def stop(): events.append('stop'); return {'stopped': True}
        def write(result): events.append('pause')
        result = safe_cleanup(active=True, collect=collect, clean=clean, stop=stop, write=write)
        self.assertEqual(events, ['diagnostics', 'clean', 'pause'])
        self.assertEqual(result['recovery'], 'PROVEN')
        events.clear()
        result = safe_cleanup(active=True, collect=collect, clean=lambda: {}, stop=stop, write=write)
        self.assertEqual(events, ['diagnostics', 'stop', 'pause'])
        self.assertEqual(result['recovery'], 'UNPROVEN')
        events.clear()
        result = safe_cleanup(active=None, collect=collect, clean=lambda: {}, stop=stop, write=write)
        self.assertEqual(events, ['diagnostics', 'stop', 'pause'])
        self.assertEqual(result['recovery'], 'UNPROVEN')

    def test_checkpoint_identity_sha_and_two_repairs(self):
        with tempfile.TemporaryDirectory() as root:
            ledger = Checkpoints(root, 'a' * 64, [2, 5])
            file = Path(root) / 'evidence.json';file.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'AUDIT_INCOMPLETE'):
                ledger.complete('one', [file], [{'rank': 2, 'clean': True, 'recovery_required': False}])
            ledger.complete('one', [file], [{'rank': r, 'clean': True, 'recovery_required': False} for r in [2,5]])
            ledger.verify_completed()
            file.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'EVIDENCE_CHANGED'):
                ledger.verify_completed()
            with self.assertRaisesRegex(ValueError, 'IDENTITY_CHANGED'):
                Checkpoints(root, 'b' * 64, [2,5])
            ledger.record_failure('two', 'timeout')
            for i in range(2):
                self.assertTrue(ledger.reviewed_repair('two', category='tool', scope='item', reason=str(i), patch_sha256='c'*64))
            self.assertFalse(ledger.reviewed_repair('two', category='tool', scope='shared', reason='still failed', patch_sha256='d'*64))
            self.assertEqual(ledger.state['phase'], 'BLOCKED_SHARED')


if __name__ == '__main__':
    unittest.main()
