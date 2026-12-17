import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from fault_injection.b3.service_visual_cache import local_only, scheduled, worker, verify_empty


class Manager:
    def __init__(self):
        self.cached,self.num_embeds_by_hash,self.request_cached_ids = {},{},{}
        self.request_hash_refs,self.freeable,self.freed = {},{},[]
        self.cache_size = self.num_free_slots = self.num_freeable_slots = 512

    def reset(self):
        raise AssertionError('inspect must not reset')


class VisualCache(unittest.TestCase):
    def setUp(self):
        self.m = Manager()
        self.s = NS(requests={},has_unfinished_requests=lambda:False,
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
