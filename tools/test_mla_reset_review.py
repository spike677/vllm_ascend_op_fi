import copy,unittest
from review_mla_state_reset import review

def fixture():
    workers=[dict(rank=r,ok=True,value=dict(members=[0,1])) for r in (0,1)]
    bootstrap=dict(ranks=[dict(rank=r,value=dict(boot_id='boot'+str(r))) for r in (0,1)])
    evidence=dict(mode='STATE_RESET',all_views_zero_verified=True,prefix_invalidated=True,old_snapshot_written=False,
                  layers=['model.layers.0.self_attn.attn','model.layers.1.self_attn.attn'],views=4,logical_bytes=128,
                  sources={n:'sha' for n in ('vllm_ascend.ops.mla','vllm_ascend.attention.mla_v1','vllm_ascend.core.kv_cache_interface')})
    rows=[dict(rank=r,ok=True,value=dict(boot_id='boot'+str(r),request_state_resolved=True,evidence=copy.deepcopy(evidence))) for r in (0,1)]
    receipt=dict(exit_code=0,recovery_proven=True,cleanup=dict(exit_code=0,recovery_mode='STATE_RESET',
        service_healthy=True,scheduler_paused=False,health_check=dict(passed=True),state_recovery=dict(workers=rows)))
    return receipt,bootstrap,workers

class MLAReviewTests(unittest.TestCase):
    def test_complete_reset(self):self.assertEqual(review(*fixture(),2)['status'],'PASSED')
    def test_missing_rank_rebuild_incomplete_layers_or_false_restore_reject(self):
        for case in ('rank','boot','layer','views','old','zero','health','paused'):
            with self.subTest(case=case):
                a,b,c=fixture();cleanup=a['cleanup'];rows=cleanup['state_recovery']['workers'];ev=rows[0]['value']['evidence']
                if case=='rank':rows.pop()
                if case=='boot':rows[0]['value']['boot_id']='new'
                if case=='layer':ev['layers'].pop()
                if case=='views':ev['views']=3
                if case=='old':ev['old_snapshot_written']=True
                if case=='zero':ev['all_views_zero_verified']=False
                if case=='health':cleanup['health_check']['passed']=False
                if case=='paused':cleanup['scheduler_paused']=True
                with self.assertRaises(AssertionError):review(a,b,c,2)

if __name__=='__main__':unittest.main()
