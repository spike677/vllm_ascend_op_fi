"""Actual region restoration, including incomplete consumption and page reuse."""
import unittest
import torch
from fault_injection.engines.region_lease import RegionLeases
from demoncat.runtime.vllm_ascend.worker_extension.persistent_kv_regions import RequestKVRegions


class CompletedStepRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.notice = dict(request_id='req', request_generation='generation-1', pages=[[0, 1]], before_free=False)
        self.data = torch.arange(8, dtype=torch.float32)
        self.original = self.data.clone()
        self.fences = []
        self.leases = RegionLeases('owner', 3, stream=lambda: 0, complete=self.fences.append)
        self.regions = RequestKVRegions(self.leases, owner_observation=lambda: self.notice, maximum_bytes=32)

    def write(self):
        self.regions.write_after_producer('key', self.data[:2], torch.tensor([42., 43.]), page=[0, 1])

    def recover(self, **overrides):
        args = dict(owner='owner', generation=3, requests={'req': 'generation-1'})
        args.update(overrides)
        self.regions.restore_after_step(**args)

    def test_before_write_has_no_bytes_or_leases_to_restore(self):
        self.recover()
        self.assertTrue(torch.equal(self.data, self.original))
        self.assertEqual(self.leases.count(), 0)

    def test_postwrite_missing_consumer_restores_but_does_not_invent_a_hit(self):
        self.write()
        self.recover()
        event = self.regions.events[0]
        self.assertTrue(torch.equal(self.data, self.original))
        self.assertEqual(self.leases.count(), 0)
        self.assertEqual(event['consumed'], 0)
        self.assertEqual(event['restored'], 1)
        self.assertIn('UNPROVEN_CONSUMER', event['restore_kind'])
        self.assertFalse(self.notice['before_free'])
        self.assertGreater(len(self.fences), 2)

    def test_consumed_region_uses_existing_restore_and_preserves_other_writes(self):
        self.write()
        self.regions.consumed('key')
        self.data[7] = 99
        self.recover()
        self.assertTrue(torch.equal(self.data[:7], self.original[:7]))
        self.assertEqual(self.data[7], 99)
        self.assertEqual(self.leases.count(), 0)
        self.assertIn('AFTER_STEP', self.regions.events[0]['restore_kind'])

    def test_changed_target_bytes_are_not_overwritten(self):
        self.write()
        self.data[0] = 77
        with self.assertRaisesRegex(RuntimeError, 'UNEXPECTED_LEGAL_UPDATE'):
            self.recover()
        self.assertEqual(self.data[0], 77)
        self.assertEqual(self.leases.count(), 1)

    def test_reused_page_or_stale_owner_cannot_restore(self):
        for mutation in ('ticket', 'notice', 'page', 'scope'):
            with self.subTest(mutation=mutation):
                self.setUp(); self.write()
                args = {}
                if mutation == 'ticket': args['requests'] = {'req': 'new-generation'}
                if mutation == 'notice': self.notice['request_generation'] = 'new-generation'
                if mutation == 'page': self.notice['pages'] = [[0, 9]]
                if mutation == 'scope': args['owner'] = 'other-owner'
                with self.assertRaises(RuntimeError): self.recover(**args)
                self.assertEqual(self.data[0], 42)
                self.assertEqual(self.leases.count(), 1)

    def test_cancelled_request_still_uses_actual_before_free(self):
        self.write()
        self.notice.update(before_free=True, request_status='FINISHED_ABORTED')
        with self.assertRaisesRegex(RuntimeError, 'WRONG_BOUNDARY'): self.recover()
        self.regions.restore_before_free()
        self.assertTrue(torch.equal(self.data, self.original))
        self.assertEqual(self.regions.events[0]['restore_kind'], 'ABORT_BEFORE_CONSUMER_BYTE_ROLLBACK')

    def test_failed_restore_retains_the_lease_and_original_error(self):
        self.write()
        self.regions.consumed('key')
        def fail(token): raise RuntimeError('DEVICE_RESTORE_FAILED')
        self.leases.restore = fail
        with self.assertRaisesRegex(RuntimeError, 'DEVICE_RESTORE_FAILED'): self.recover()
        self.assertEqual(self.leases.count(), 1)
        self.assertEqual(self.data[0], 42)
