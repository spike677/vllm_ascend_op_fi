import copy
import unittest
from review_qsa_state_reset import review


class ResetReviewTests(unittest.TestCase):
    def fixture(self):
        workers=[dict(rank=n,ok=True,value=dict(members=[2,5])) for n in (2,5)]
        bootstrap=dict(ranks=[dict(rank=n,value=dict(boot_id=str(n))) for n in (2,5)])
        rows=[]
        for n in (2,5):
            evidence=dict(mode='STATE_RESET',all_views_zero_verified=True,prefix_invalidated=True,
                old_snapshot_written=False,logical_bytes=128,views=3,
                layers=['model.layers.3.self_attn.indexer.raw_key_cache',
                    'model.layers.3.self_attn.indexer.compressed_key_cache','model.layers.3.self_attn.attn'],
                sources={'vllm.models.qwen4_exp.common.qsa_indexer':'a'*64,'vllm_ascend.models.qwen4_exp.qsa':'b'*64})
            rows.append(dict(rank=n,ok=True,value=dict(boot_id=str(n),request_state_resolved=True,evidence=evidence)))
        receipt=dict(exit_code=0,recovery_proven=True,cleanup=dict(exit_code=0,recovery_mode='STATE_RESET',
            service_healthy=True,scheduler_paused=False,health_check=dict(passed=True),state_recovery=dict(workers=rows)))
        return receipt,bootstrap,workers

    def test_reset_and_same_boot(self):
        self.assertTrue(review(*self.fixture())['same_worker_boots'])

    def test_rebuild_missing_rank_and_missing_qsa_owner_do_not_pass(self):
        for bad in ('boot','rank','owner','snapshot'):
            receipt,bootstrap,workers=self.fixture()
            rows=receipt['cleanup']['state_recovery']['workers']
            if bad=='boot': rows[0]['value']['boot_id']='new-process'
            elif bad=='rank': rows.pop()
            elif bad=='owner': rows[0]['value']['evidence']['layers'].pop(1)
            else: rows[0]['value']['evidence']['old_snapshot_written']=True
            with self.subTest(bad=bad),self.assertRaises(AssertionError): review(receipt,bootstrap,workers)


if __name__=='__main__':unittest.main()
