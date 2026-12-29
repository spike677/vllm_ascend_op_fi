"""CPU-only adapter, native transfer and whole-group cleanup regressions."""
import json
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from dcatpfi_tools.effects.runtime import RuntimeBridge
from dcatpfi_tools.effect_sampling import Sampling
from dcatpfi_tools.effect_transfer import Transfers
import test_effect_muse as muse
from test_effect_sampling import NAMES, V1, V2, hook, register, scores, W


class RuntimeTests(unittest.TestCase):
    def test_discovery_is_inert_and_reuses_captured_signatures(self):
        for runner, kind in ((V1(), 'MRv1'), (V2(), 'MRv2'), (muse.Run(), 'MRv2')):
            with self.subTest(kind=kind, runner=type(runner).__name__):
                spec = muse.SPEC if isinstance(runner, muse.Run) else None
                session = Sampling(runner, muse.Tokenizer(), W, (7,), 13, NAMES[0], 'high', spec=spec)
                self.assertIsInstance(session.runtime, RuntimeBridge)
                self.assertEqual(session.kind, kind)
                self.assertEqual(session.hooks, [])
                self.assertTrue(all(method.original() for method, _ in session.methods))
                with patch('inspect.signature', side_effect=AssertionError('late signature lookup')):
                    session.attach()
                    if kind == 'MRv1':
                        runner._sample(logits=scores())
                    else:
                        register(runner)
                        runner.sample(hidden_states=scores(7 if spec else 2), input_batch=runner.batch)
                    self.assertIsNone(session.reason)
                    self.assertGreater(session.counts['calls'], 0)
                    session.detach()
                self.assertEqual(session.hooks, [])
                self.assertTrue(all(method.original() for method, _ in session.methods))

    def test_signature_drift_refused_before_install(self):
        for target, key, reason in (('runner', '_sample', 'SAMPLER_INTERFACE'),
                                    ('sampler', 'add_request', 'REQUEST_INTERFACE'),
                                    ('sampler', 'apply_sampling_params', 'TARGET_INTERFACE'),
                                    ('rejection_sampler', '_verify', 'VERIFY_INTERFACE')):
            runner = V1() if target == 'runner' else muse.Run()
            owner = runner if target == 'runner' else getattr(runner, target)
            def changed(unknown):
                pass
            setattr(owner, key, changed)
            with self.assertRaisesRegex(ValueError, 'EFFECT_' + reason):
                if target == 'runner':
                    hook(runner)
                else:
                    muse.attach(runner)
            self.assertIs(getattr(owner, key), changed)
            self.assertNotIn('sample', vars(runner))
            self.assertNotIn('sample', vars(runner.sampler))

    def test_partial_install_restores_instance_override_and_keeps_new_owner(self):
        r = V2()
        original = r.sample
        r.sample = original
        h = hook(r)
        def replacement(*args):
            pass
        r.sampler.add_request = replacement
        with self.assertRaisesRegex(ValueError, 'EFFECT_METHOD'):
            h.attach()
        self.assertEqual(h.hooks, [])
        self.assertIs(r.sample, original)
        self.assertIs(r.sampler.add_request, replacement)
        self.assertNotIn('apply_sampling_params', vars(r.sampler))

    def test_replaced_draft_cache_invalidates_binding(self):
        r = muse.Run()
        r.speculator = NS(draft_logits=r.rejection_sampler.cache)
        h = muse.attach(r)
        original = r.speculator.draft_logits
        r.speculator.draft_logits = object()
        self.assertFalse(h.bound())
        r.speculator.draft_logits = original
        self.assertTrue(h.bound())
        h.detach()


class Forwarder:
    """Same forwarding shape as the Ascend Mamba/C8 wrapper, no simulated drain."""
    def __init__(self, inner):
        self._connector = inner

    def pre_forward(self, *args, **kwargs):
        return self._connector.pre_forward(*args, **kwargs)

    def post_forward(self, ids, *args, **kwargs):
        return self._connector.post_forward(ids, *args, **kwargs)

    def finalize_step(self):
        return self._connector.finalize_step()


class TransferTests(unittest.TestCase):
    def setUp(self):
        case = muse.Muse()
        self.addCleanup(case.doCleanups)
        self.c = case.controls()
        self.worker = self.c.native.workers[2]
        self.runner = self.worker.model_runner
        self.kv = self.runner.kv_connector
        self.effect = NAMES[0]

    def inject(self):
        self.generation = self.c.run_cli('inject ' + self.effect)['generation']
        self.hooks = [worker._dcat_effect_state.hook for worker in self.c.native.workers]
        self.h = self.hooks[2]

    def blocked(self, reason='EFFECT_TRANSFER_PENDING'):
        with patch.object(muse.rpc.client.time, 'sleep'):
            refused = self.c.run_cli('clean ' + self.effect, code=4)
        self.assertFalse(refused['all_stopped'])
        self.assertTrue(refused['retry_same_generation'])
        self.assertEqual(refused['generation'], self.generation)
        self.assertEqual(refused['reason'], [dict(rank=2, reason=reason)])
        self.assertTrue(all(h.stopped and h.bound() for h in self.hooks))
        self.assertEqual(self.worker._dcat_effect_state.phase, 'stopping')

    def clean(self):
        done = self.c.run_cli('clean ' + self.effect)
        self.assertTrue(done['all_stopped'])
        self.assertEqual(done['generation'], self.generation)
        self.assertTrue(all(not h.hooks and not h.pending for h in self.hooks))
        self.assertTrue(all(m.original() for h in self.hooks for m, _ in h.methods))
        for reply in (done, self.c.run_cli('clean ' + self.effect),
                      self.c.run_cli('query ' + self.effect)):
            self.assertEqual(reply['phase'], 'clean')
            self.assertEqual(reply['generation'], self.generation)
            self.assertTrue(all(not w['attached'] and not w['pending'] and not w['sampling_error']
                                for w in reply['workers']))
            self.assertEqual(reply['workers'][2]['transfer'], done['workers'][2]['transfer'])
        return done['workers'][2]['transfer']

    def test_missing_finalize_still_blocks_native_pending_and_error(self):
        self.kv.finalize_step = None
        self.inject()
        self.assertNotIn('pre_forward', vars(self.kv))
        self.assertNotIn('post_forward', vars(self.kv))
        self.assertFalse(self.h.transfer.observed)
        self.kv._has_pending_transfers = True
        self.blocked()
        self.kv._has_pending_transfers = False
        self.kv._poll_error = RuntimeError('private cause')
        self.blocked('EFFECT_TRANSFER_ERROR')
        self.kv._poll_error = None
        self.kv._pending_load_kwargs = {}
        self.blocked()
        self.kv._pending_load_kwargs = None
        self.kv._held_results = [1]
        self.blocked()
        self.kv._held_results.clear()
        self.kv._last_taker = 1
        self.blocked()
        self.kv._last_taken = 1
        report = self.clean()
        self.assertEqual(report['missing'], 'finalize_step')
        self.assertIsNone(report['pending'])
        self.assertEqual(report['lifecycle'], 'unverified')

    def test_guard_rechecked_at_detach_without_observer(self):
        self.kv.finalize_step = None
        self.inject()
        self.kv._has_pending_transfers = True
        with self.assertRaisesRegex(ValueError, 'EFFECT_TRANSFER_PENDING'):
            self.h.detach()
        self.assertTrue(self.h.bound())
        self.kv._has_pending_transfers = False
        self.kv._poll_error = RuntimeError()
        with self.assertRaisesRegex(ValueError, 'EFFECT_TRANSFER_ERROR'):
            self.h.detach()
        self.kv._poll_error = None
        self.clean()

    def test_pending_before_attach_without_finalize_installs_nothing(self):
        self.kv.finalize_step = None
        self.kv._has_pending_transfers = True
        h = Sampling(self.runner, self.runner.tokenizer, W, (7,), 13, self.effect, 'high', spec=muse.SPEC)
        h.transfer = Transfers(h, self.worker.vllm_config.kv_transfer_config)
        with self.assertRaisesRegex(ValueError, 'EFFECT_TRANSFER_PENDING'):
            h.attach()
        self.assertFalse(h.hooks)
        self.assertNotIn('sample', vars(self.runner))

    def test_nested_forwarders_cover_inner_defer_and_each_queue(self):
        outer = self.runner.kv_connector = Forwarder(Forwarder(self.kv))
        self.inject()
        outer.pre_forward()
        outer.post_forward(set(), True)
        self.assertTrue(self.h.transfer.report()['deferred'])
        self.blocked()
        self.kv._has_pending_transfers = True
        outer.finalize_step()
        self.assertEqual(self.kv.waits, 1)
        self.blocked()
        self.kv._has_pending_transfers = False
        outer._held_results = [object()]
        self.blocked()
        outer._held_results.clear()
        report = self.clean()
        self.assertEqual(report['finalized_steps'], 1)
        self.assertEqual(report['finished_receiving'], 1)
        self.assertEqual(self.kv.waits, 1)
        for obj in (outer, outer._connector, self.kv):
            self.assertTrue({'pre_forward', 'post_forward', 'finalize_step'}.isdisjoint(vars(obj)))

    def test_inner_guard_without_forward_callbacks_or_worker_details(self):
        inner = NS(_has_pending_transfers=False)
        self.runner.kv_connector = Forwarder(inner)
        self.inject()
        self.assertFalse(self.h.transfer.observed)
        inner._has_pending_transfers = True
        self.blocked()
        inner._has_pending_transfers = False
        self.assertEqual(self.clean()['lifecycle'], 'unverified')

    def test_replacing_an_inner_adapter_cannot_prove_idle(self):
        outer = self.runner.kv_connector = Forwarder(self.kv)
        self.inject()
        outer._connector = muse.Bridge()
        with self.assertRaisesRegex(ValueError, 'EFFECT_CONNECTOR_DRIFT'):
            self.h.detach()
        self.assertTrue(self.h.hooks)
        outer._connector = self.kv
        self.clean()

    def test_post_default_true_and_explicit_false(self):
        def post(ids, defer_finalize=True):
            return NS(finished_recving=ids)
        self.kv.post_forward = post
        self.inject()
        self.kv.pre_forward()
        self.kv.post_forward(set(), defer_finalize=False)
        self.assertFalse(self.h.transfer.busy())
        self.kv.pre_forward()
        self.kv.post_forward(set())
        self.blocked()
        self.kv.finalize_step()
        self.assertEqual(self.clean()['finalized_steps'], 2)
        self.assertIs(self.kv.post_forward, post)

    def test_missing_known_guard_requires_recovery_without_breaking_report(self):
        self.kv._has_pending_transfers = False
        self.inject()
        del self.kv._has_pending_transfers
        self.blocked('EFFECT_TRANSFER_STATE')
        self.kv._has_pending_transfers = False
        self.clean()

    def test_native_poll_in_flight_is_not_reissued(self):
        self.check_poll()

    def test_native_poll_without_finalize_still_blocks_detach(self):
        self.kv.finalize_step = None
        self.check_poll()

    def check_poll(self):
        entered, release = threading.Event(), threading.Event()
        calls = []
        def poll(ids):
            calls.append(ids)
            entered.set()
            release.wait(10)
            return NS(finished_recving={'native'})
        self.kv._get_transfer_results = poll
        self.inject()
        thread = threading.Thread(target=self.kv._get_transfer_results, args=(set(),))
        thread.start()
        try:
            self.assertTrue(entered.wait(3))
            self.blocked()
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(calls, [set()])
        self.assertEqual(self.clean()['finished_receiving'], 1)
        self.assertIs(self.kv._get_transfer_results, poll)

    def test_broken_child_details_cannot_strand_stopping(self):
        class Details:
            broken = False
            @property
            def _connectors(self):
                if self.broken:
                    raise RuntimeError('do not serialize me')
                return []
        details = self.kv.kv_connector = Details()
        self.inject()
        self.kv.pre_forward()
        self.kv.post_forward(set())
        details.broken = True
        self.assertEqual(self.c.run_cli('query ' + self.effect)['phase'], 'active')
        report = self.clean()
        self.assertEqual(report['audit'], 'unverified')
        self.assertIn('connector_details', report['warnings'])
        self.assertNotIn('do not serialize me', json.dumps(report))
        self.assertFalse(report['remote_read_verified'])
        self.assertIsNone(self.h.reason)
        self.assertIsNone(self.worker._dcat_effect_state.hook)

    def test_malformed_multiconnector_config_is_soft(self):
        self.worker.vllm_config.kv_transfer_config = NS(
            kv_connector='MultiConnector', kv_role='kv_both',
            kv_connector_extra_config=dict(connectors=None, password='private-value'))
        self.inject()
        register(self.runner)
        self.runner.sample(muse.scores(7), self.runner.batch)
        self.assertGreater(self.h.counts['calls'], 0)
        report = self.clean()
        self.assertEqual(report['config']['connector'], 'MultiConnector')
        self.assertIn('connector_children', report['warnings'])
        self.assertNotIn('private-value', json.dumps(report))
        self.assertFalse(report['remote_read_verified'])

    def test_throwing_and_renamed_statistics_only_reduce_audit(self):
        class Result:
            @property
            def finished_recving(self):
                raise RuntimeError('private transfer failure')
        outputs = [Result(), NS(new_name={'private request'})]
        def post(ids, defer_finalize=False):
            return outputs[ids]
        self.kv.post_forward = post
        self.inject()
        for i, result in enumerate(outputs):
            self.kv.pre_forward()
            self.assertIs(self.kv.post_forward(i), result)
        self.assertIsNone(self.h.reason)
        report = self.clean()
        self.assertEqual(report['errors'], 1)
        self.assertEqual(report['audit'], 'unverified')
        self.assertEqual(report['lifecycle'], 'observed')
        self.assertIn('finished_recving', report['warnings'])
        self.assertIn('transfer_results', report['warnings'])
        self.assertNotIn('private', json.dumps(report))
        self.assertFalse(report['remote_read_verified'])
