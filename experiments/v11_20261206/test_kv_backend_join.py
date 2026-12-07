import copy
import unittest
from unittest.mock import patch
from test_kv_writer_fragment import fixture as writer_fixture
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.kv_backend_join import review_io


def fixture():
    _,b,e=writer_fixture()
    b['block_table_layout']=dict(physical_block_size=4,logical_block_size=4,block_size=4,
        blocks_per_phys_block=1,use_hybrid_blocks=False,dcp_world_size=1,dcp_rank=0)
    rb=copy.deepcopy(b);rb.update(boundary='reader',call=10)
    re=copy.deepcopy(e);re.update(boundary='reader',call=10)
    events=[dict(kind='frame_begin',frame=1,scheduler_notices=[{'actual':3}]),b,e,rb,re]
    for i,event in enumerate(events):event['sequence']=i
    page=dict(complete=True,truncated=False,errors=[],active_frames=0,cursor=0,next_cursor=len(events),
        capture_id='live',rank=0,total_events=len(events),events=events)
    page['sha256']=fingerprint(page)
    common=dict(phase='baseline',rank=0,boot_id='boot',members=[0,1],engine_id='engine')
    r=dict(common,complete=True,errors=[],engine_sources={'actual':'sha'},roles={'attention.full_attention_backend':['layer.3']},pages=[page])
    r['sha256']=fingerprint(r)
    release=dict(common,sources={'actual':'sha'},pages=[dict(events=[dict(kind='before_execute',payload=copy.deepcopy(b['notice']))])])
    return r,release


class KVBackendJoinTests(unittest.TestCase):
    def run_join(self,r,s):
        # Fragment arithmetic/schema and signed release proofs have separate
        # tests; these cases isolate the cross-boundary join, not their logic.
        with patch('fault_injection.b3.kv_backend_join.release_review',return_value={'sha256':'a'*64}), \
             patch('fault_injection.b3.kv_backend_join.writer_fragment',return_value={'sha256':'b'*64}), \
             patch('fault_injection.b3.kv_backend_join.reader_fragment',return_value={'actual_cache_reader':True}):
            return review_io(r,s)

    def test_engine_writer_reader_join_does_not_grant_mutation_recovery(self):
        p=self.run_join(*fixture());self.assertEqual(len(p['calls']),1)
        self.assertFalse(p['binding_granted']);self.assertFalse(p['mutation_recovery_proven'])

    def test_foreign_step_cache_layout_or_layer_refused(self):
        for mutate in (
            lambda r,s:s.update(boot_id='other'),
            lambda r,s:s['pages'][0]['events'][0]['payload'].update(request_generation='other'),
            lambda r,s:r['pages'][0]['events'][0].update(scheduler_notices=[{'other':3}]),
            lambda r,s:r['pages'][0]['events'][3]['caches'][0][0].update(storage_id='other'),
            lambda r,s:r['pages'][0]['events'][3]['block_table_layout'].update(dcp_world_size=2),
            lambda r,s:r['roles']['attention.full_attention_backend'].append('missing'),
        ):
            r,s=fixture();mutate(r,s)
            p=r['pages'][0];p['sha256']=fingerprint({k:v for k,v in p.items() if k!='sha256'})
            r['sha256']=fingerprint({k:v for k,v in r.items() if k!='sha256'})
            with self.assertRaises(ValueError):self.run_join(r,s)
