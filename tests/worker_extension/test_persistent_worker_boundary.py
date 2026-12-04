import concurrent.futures
import unittest
from types import SimpleNamespace as NS

import torch
from fault_injection.engines.region_lease import RegionLeases
from demoncat.runtime.vllm_ascend.worker_extension.persistent_kv_regions import RequestKVRegions
from demoncat.runtime.vllm_ascend.worker_extension.persistent_worker_boundary import WorkerBoundaryProvider
from test_persistent_step_guard import Group
from demoncat.runtime.vllm_ascend.worker_extension.persistent_worker_status import settlement


class Runner:
    def __init__(self): self.calls = 0
    def execute_model(self, scheduler):
        self.calls += 1
        return dict(result='actual-model-result', call=self.calls)


class ExistingProviderFixture:
    """Test-only model producer. Restoration is the real shared implementation."""
    region_kind = 'persistent_kv'
    def __init__(self, rank, fail=False):
        self.worker = NS(rank=rank, _v2_page_tickets={'r': 'g'}, _v2_page_notices={
            'r': dict(request_id='r', request_generation='g', before_free=False,
                      pages=[[0, 1]], full_attention_layers=['layer'])})
        self.runner = Runner(); self.sites = [('layer', None)]
        self.current_request = 'r'; self.inside = 0; self.failure = None
        self.enabled = self._registered = False; self.fail = fail
        self.data = torch.tensor([1., 2.]); self.original_data = self.data.clone()
        self.regions = None; self.slot_by_name = {}; self.clean_calls = 0
        self.context=dict(boundary=lambda:dict(accepting=True,inflight=0))

    def dispatch(self, action, settings, *, owner, generation):
        if action == 'register':
            self.regions = RequestKVRegions(RegionLeases(owner, generation, stream=lambda: 0,
                complete=lambda s: None), owner_observation=self.owner_observation, maximum_bytes=32)
            self._registered = True
        elif action == 'enable':
            original = self.runner.execute_model
            def execute(scheduler):
                self.inside += 1
                try:
                    if not self.regions.entries:
                        self.regions.write_after_producer('key', self.data, torch.tensor([41., 42.]), page=[0, 1])
                    result = original(scheduler)
                    if self.fail: self.failure = 'POST_REAL_RESULT_PROOF_MISSING'
                    else: self.regions.consumed('key')
                    return result
                finally: self.inside -= 1
            self.hook = execute; self.runner.execute_model = execute; self.enabled = True
        elif action in ('clean', 'disable', 'unregister'):
            self.clean_calls += 1
            assert not self.regions.entries, 'Existing clean requires region restoration first'
            if self.enabled:
                assert vars(self.runner).get('execute_model') is self.hook
                del self.runner.execute_model
            self.enabled = self._registered = False
        return self.query(owner=owner, generation=generation)

    def query(self, **scope):
        boundary=self.context['boundary']()
        count = len(self.regions.entries) if self.regions else 0
        return dict(**scope, enabled=self.enabled, registered=self._registered, inflight=self.inside,
            persistent_leases=count, leases=count, owned_hooks=int(self.enabled), failure=self.failure,
            boundary=boundary,recovery=dict(bytes_restored=count == 0, resources_zero=count == 0 and not self.enabled and not self._registered))


class WorkerBoundaryTests(unittest.TestCase):
    def prepare(self, fail_rank=1):
        group = Group(); self.providers = []; self.facades = []
        for rank in range(2):
            p = ExistingProviderFixture(rank, fail=rank == fail_rank)
            f = WorkerBoundaryProvider(p, ranks=[0, 1], exchange=group.exchange, fence=lambda: None)
            for action in ('prepare', 'register', 'check', 'enable'):
                f.dispatch(action, {}, owner='owner', generation=3)
            self.providers.append(p); self.facades.append(f)

    def run_pair(self, ids):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(p.runner.execute_model, NS(num_scheduled_tokens={i: 1 for i in ids}))
                    for p in self.providers]
            result = []
            for job in jobs:
                try: result.append(job.result(timeout=5))
                except Exception as exc: result.append(exc)
        return result

    def test_one_rank_missing_consumer_restores_actual_bytes_and_continues_service(self):
        self.prepare()
        output = self.run_pair(['r'])
        self.assertEqual(output, [dict(result='actual-model-result', call=1)] * 2)
        for p, f in zip(self.providers, self.facades):
            self.assertEqual(p.clean_calls, 1)
            self.assertTrue(torch.equal(p.data, p.original_data))
            self.assertEqual(p.regions.leases.count(), 0)
            self.assertNotIn('execute_model', vars(p.runner))
            view = f.query(owner='owner', generation=3)
            self.assertEqual(view['affected_request_ids'], ['r'])
            self.assertFalse(view['recovery_required'])
            self.assertEqual(p.runner.execute_model(NS(num_scheduled_tokens={'next': 1}))['call'], 2)
        self.assertEqual(self.providers[1].regions.events[0]['consumed'], 0)

    def test_multi_request_frame_restores_before_model_and_does_not_write(self):
        self.prepare(fail_rank=None)
        output = self.run_pair(['a', 'b'])
        self.assertTrue(all(type(x) is dict for x in output))
        for p, f in zip(self.providers, self.facades):
            self.assertEqual(p.regions.events, [])
            self.assertTrue(torch.equal(p.data, p.original_data))
            self.assertFalse(f.guard.recovery_required)

    def test_multi_frame_skips_partial_requests_and_new_single_request_rearms(self):
        self.prepare(fail_rank=None)
        for ids in (['a','b'],['a']):
            self.assertTrue(all(type(x)is dict for x in self.run_pair(ids)))
            for p,f in zip(self.providers,self.facades):
                self.assertFalse(p.enabled);self.assertTrue(f.guard.paused)
                self.assertEqual(p.regions.events,[])
                self.assertTrue(torch.equal(p.data,p.original_data))
        self.assertTrue(all(type(x)is dict for x in self.run_pair(['r'])))
        for p,f in zip(self.providers,self.facades):
            self.assertTrue(p.enabled);self.assertFalse(f.guard.paused)
            self.assertEqual(p.regions.events[0]['consumed'],1)
            self.assertFalse(torch.equal(p.data,p.original_data))
            self.assertEqual(p.runner.calls,3)

    def test_distinct_rank_native_owners_are_checked_against_their_own_receipts(self):
        self.prepare()
        f=self.facades[1]
        # Rebuild the fixture with its own real Runtime-style native scope.
        p=ExistingProviderFixture(1,fail=True)
        other=WorkerBoundaryProvider(p,ranks=[0,1],exchange=f.exchange,fence=lambda:None)
        for action in ('prepare','register','check','enable'):
            other.dispatch(action,{},owner='rank1-owner',generation=8)
        self.providers[1]=p;self.facades[1]=other
        self.run_pair(['r'])
        members=[dict(rank=i) for i in range(2)]
        rows=[dict(worker=members[i],response={'provider_state':f.query(**f.scope)}) for i,f in enumerate(self.facades)]
        self.assertEqual(settlement(rows,members)['classification'],'B')

    def test_one_rank_restore_failure_closes_both_and_never_replays_model(self):
        self.prepare()
        def fail_restore(**kwargs): raise RuntimeError('RESTORE_DEVICE_FAILURE')
        self.providers[1].regions.restore_after_step = fail_restore
        result = self.run_pair(['r'])
        self.assertTrue(all(isinstance(x, RuntimeError) for x in result))
        for p, f in zip(self.providers, self.facades):
            self.assertTrue(f.query(owner='owner', generation=3)['recovery_required'])
            with self.assertRaisesRegex(RuntimeError, 'INFERENCE_REFUSED'):
                p.runner.execute_model(NS(num_scheduled_tokens={'next': 1}))
            self.assertEqual(p.runner.calls, 1)

    def test_held_request_notice_is_not_replaced_by_other_request(self):
        self.prepare(fail_rank=None)
        p = self.providers[0]
        p.worker._v2_kv_notice = dict(request_id='other', request_generation='new', pages=[[0, 9]])
        self.assertEqual(p.owner_observation()['request_id'], 'r')
        p.worker._v2_page_tickets['r'] = 'reused'
        with self.assertRaisesRegex(RuntimeError, 'GENERATION_CHANGED'): p.owner_observation()

    def test_query_correlates_recovery_and_rejects_other_scope_proof(self):
        self.prepare();self.run_pair(['r'])
        members=[dict(rank=i) for i in range(2)]
        rows=[dict(worker=members[i],response={'provider_state':f.query(owner='owner',generation=3)})
              for i,f in enumerate(self.facades)]
        result=settlement(rows,members)
        self.assertEqual(result['classification'],'B');self.assertFalse(result['recovery_required'])
        rows[1]['response']['provider_state']['worker_boundary']['recovery']['ranks'][0]['owner']='stale-owner'
        self.assertTrue(settlement(rows,members)['recovery_required'])
        with self.assertRaisesRegex(RuntimeError,'RANKS_REQUIRED'):settlement(rows[:1],members)
