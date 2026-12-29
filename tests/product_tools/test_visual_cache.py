import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from fault_injection.b3.service_visual_cache import local_only, scheduled, worker, verify_drained, verify_empty


class Manager:
    def __init__(self):
        self.cached,self.num_embeds_by_hash,self.request_cached_ids = {},{},{}
        self.request_hash_refs,self.freeable,self.freed = {},{},[]
        self.cache_size = self.num_free_slots = self.num_freeable_slots = 512

    def reset(self):
        raise AssertionError('inspect must not reset')


class V2Runner:
    __module__ = 'vllm_ascend.worker.v2.model_runner'
    supports_mm_inputs = is_first_pp_rank = True

    def __init__(self):
        outputs = {}
        self.encoder_cache = NS(encoder_outputs=outputs, mm_features={},
                                reset_encoder_cache=outputs.clear)

    def prepare_inputs(self):
        raise AssertionError('cache inspection must not schedule')

    def reset_encoder_cache(self):
        self.encoder_cache.reset_encoder_cache()


class VisualCache(unittest.TestCase):
    def setUp(self):
        self.m = Manager()
        self.s = NS(requests={},has_unfinished_requests=lambda:False,get_request_counts=lambda:(0,0),
                    ec_connector=None,encoder_cache_manager=self.m)
        self.core = NS(is_scheduler_paused=lambda:True,has_work=lambda:False,batch_queue=[],
                       scheduler=self.s,reset_encoder_cache=lambda:None)
        self.q = NS(encoder_cache=NS(encoder_outputs={},mm_features={}),reset_encoder_cache=lambda:None)
        self.v = NS(encoder_cache={},cpu_encoder_cache={},tmp_encoder_cache={},cached={},
                    _pending_encoder_cache_copies=[],reset_encoder_cache=lambda:None)

    def inspect(self):
        fixture = NS(EncoderCacheManager=Manager)
        with patch.dict(sys.modules,{'vllm.v1.core.encoder_cache_manager':fixture}):
            return scheduled(self.core)

    def actors(self,model):
        return [dict(rank=r,ok=True,encoder=worker(self.q if model=='q4' else self.v,model))
                for r in (4,1,7,0,6,2,3,5)]

    def test_isolation_before_reset(self):
        for pending in ((0,1), (1,0), (0,), (0,False)):
            with patch.object(self.s, 'get_request_counts', return_value=pending), self.assertRaisesRegex(
                    ValueError,'IN_FLIGHT'):
                self.inspect()
        self.s.ec_connector = object()
        with self.assertRaisesRegex(ValueError,'CONNECTOR'):
            self.inspect()
        self.s.ec_connector = None
        self.core.batch_queue.append('scheduled')
        with self.assertRaisesRegex(ValueError,'IN_FLIGHT'):
            self.inspect()
        with self.assertRaisesRegex(ValueError,'EXTERNAL_ENCODER'):
            local_only(NS(ec_transfer_config=object()))
        with self.assertRaisesRegex(ValueError,'CUSTOM_MANAGER'):
            local_only(NS(ec_manager_config=NS(get_encoder_cache_manager_obj=lambda:Manager)))

    def test_all_members_in_real_order(self):
        members = (4,1,7,0,6,2,3,5)
        rows = self.actors('q4')
        verify_empty(self.inspect(),rows,members,'q4')
        for bad in [rows[1:],rows[::-1],rows[1:]+rows[-1:]]:
            with self.assertRaisesRegex(ValueError,'RANKS'):
                verify_empty(self.inspect(),bad,members,'q4')
        rows[3]['encoder']['caches']['encoder_outputs'] = 1
        with self.assertRaisesRegex(ValueError,'WORKER_STALE'):
            verify_empty(self.inspect(),rows,members,'q4')

    def test_v41_v2_reset_does_not_release_a_request(self):
        runner = V2Runner()
        cache = runner.encoder_cache
        cache.encoder_outputs['img'] = object()
        members = (3, 0)
        rows = [dict(rank=r, ok=True, encoder=worker(runner, 'v41')) for r in members]
        verify_drained(self.inspect(), rows, members, 'v41', runner='v2')
        with self.assertRaisesRegex(ValueError, 'WORKER_STALE'):
            verify_empty(self.inspect(), rows, members, 'v41', runner='v2')
        cache.mm_features['pending'] = ['img']
        runner.reset_encoder_cache()
        for row in rows:
            row['encoder'] = worker(runner, 'v41')
        self.assertEqual(rows[0]['encoder'], dict(caches=dict(encoder_outputs=0),request_inputs=1))
        for check in (verify_empty, verify_drained):
            with self.assertRaisesRegex(ValueError, 'REQUEST_INPUTS'):
                check(self.inspect(), rows, members, 'v41', runner='v2')
        cache.mm_features.clear()
        for row in rows:
            row['encoder'] = worker(runner, 'v41')
        verify_empty(self.inspect(), rows, members, 'v41', runner='v2')
        # Neither a legacy V1 census nor a missing scheduler index proves V2.
        with self.assertRaisesRegex(ValueError, 'WORKER_STALE'):
            verify_empty(self.inspect(), rows, members, 'v41')
        self.m.request_hash_refs['pending'] = {'img': 1}
        with self.assertRaisesRegex(ValueError, 'SCHEDULER_READERS'):
            verify_drained(self.inspect(), rows, members, 'v41', runner='v2')
        del self.m.request_hash_refs
        with self.assertRaisesRegex(ValueError, 'SCHEDULER_STALE'):
            verify_empty(self.inspect(), rows, members, 'v41', runner='v2')

    def test_v2_requires_a_local_encoder_and_both_tables(self):
        runner = V2Runner()
        for key, bad in [('supports_mm_inputs',False),('is_first_pp_rank',False),
                         ('encoder_cache',None),('tmp_encoder_cache',{}),('prepare_inputs',None)]:
            with self.subTest(key=key), patch.object(runner,key,bad,create=True), self.assertRaises(
                    ValueError):
                worker(runner,'v41')
        for key in ('reset_encoder_cache', 'mm_features', 'encoder_outputs'):
            with patch.object(runner.encoder_cache, key, None), self.assertRaises(ValueError):
                worker(runner, 'v41')
        with patch.object(self.v,'_pending_encoder_cache_copies',None), self.assertRaises(ValueError):
            worker(self.v,'v41')

    def test_queue_or_reader_omissions_are_not_zero_counts(self):
        del self.core.batch_queue
        with self.assertRaisesRegex(ValueError,'IN_FLIGHT'):
            self.inspect()
        self.core.batch_queue = None
        self.core.batch_queue_size = 2
        with self.assertRaisesRegex(ValueError,'IN_FLIGHT'):
            self.inspect()
        self.core.batch_queue_size = 1
        self.inspect()
        self.s.requests['finishing'] = object()
        with self.assertRaisesRegex(ValueError,'IN_FLIGHT'):
            self.inspect()
        self.s.requests.clear()
        del self.m.request_cached_ids
        with self.assertRaisesRegex(ValueError,'MISSING_REQUEST_CACHED_IDS'):
            self.inspect()

    def test_references_are_counted_before_and_after_the_native_reset(self):
        members = (4,1,7,0,6,2,3,5)
        rows = self.actors('q4')
        self.m.cached['x'] = {'a','b'}
        self.m.cached['y'] = {'a'}
        self.assertEqual(self.inspect()['counts']['reader_links'],3)
        with self.assertRaisesRegex(ValueError,'SCHEDULER_READERS'):
            verify_drained(self.inspect(),rows,members,'q4')
        self.m.cached.update(x=set(),y=set())
        verify_drained(self.inspect(),rows,members,'q4')
        self.m.cached.clear()
        encoder=rows[3]['encoder']
        for bad in (1,None,True,False,0.0,'0',-1):
            encoder['request_inputs']=bad
            for check in (verify_drained,verify_empty):
                with self.assertRaisesRegex(ValueError,'REQUEST_INPUTS'):
                    check(self.inspect(),rows,members,'q4')
        del encoder['request_inputs']
        with self.assertRaisesRegex(ValueError,'REQUEST_INPUTS'):
            verify_empty(self.inspect(),rows,members,'q4')
        self.m.cached['x'] = {}
        with self.assertRaisesRegex(ValueError,'READER_MAP'):
            self.inspect()

    def test_reset_ack_does_not_prove_invalidation(self):
        rows = self.actors('v41')
        members = tuple(r['rank'] for r in rows)
        verify_empty(self.inspect(),rows,members,'v41')
        self.m.freeable['old'] = True
        with self.assertRaisesRegex(ValueError,'SCHEDULER_STALE'):
            verify_empty(self.inspect(),rows,members,'v41')
        self.m.freeable.clear()
        self.m.num_free_slots -= 1
        with self.assertRaisesRegex(ValueError,'SCHEDULER_STALE'):
            verify_empty(self.inspect(),rows,members,'v41')
        self.m.num_free_slots += 1
        self.v._pending_encoder_cache_copies.append('transfer')
        with self.assertRaisesRegex(ValueError,'WORKER_STALE'):
            verify_empty(self.inspect(),self.actors('v41'),members,'v41')
