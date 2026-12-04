import copy,unittest
from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import AUTO,MEASURED,policy,from_ranks,core_recovered,registration_recovery

class RecoveryPolicy(unittest.TestCase):
    def test_explicit_protocol_all_rank_and_old_default(self):
        self.assertEqual(from_ranks([{},{}]),AUTO)
        self.assertEqual(from_ranks([{'recovery_protocol':MEASURED}]*2),MEASURED)
        for rows in ([],[{},dict(recovery_protocol=MEASURED)],[dict(recovery_protocol='skip_all')]):
            with self.assertRaises(ValueError):from_ranks(rows)
    def test_daily_core_recovery_is_not_measured_recovery(self):
        r=dict(bytes_restored=True,resources_zero=True,restored=True,canary_exact=None)
        self.assertTrue(core_recovered(r,MEASURED));self.assertFalse(core_recovered(r,AUTO))
        with self.assertRaisesRegex(ValueError,'MEASURED_RECOVERY_REQUIRED'):
            registration_recovery(r,None,owner='a',generation=1,deployment_sha256='a'*64,ranks=[0,1])
        for k in ('bytes_restored','resources_zero','restored'):
            self.assertFalse(core_recovered(dict(r,**{k:False}),MEASURED))
    def test_registration_identity_rank_and_byte_evidence(self):
        r=dict(bytes_restored=True,resources_zero=True,restored=True)
        kw=dict(owner='a',generation=2,deployment_sha256='d'*64,ranks=[0,1])
        fp=dict(hidden_sha256=['a'*64,'b'*64],logits_sha256=['c'*64,'d'*64])
        p=dict(owner='a',generation=2,deployment_sha256='d'*64,ranks=[dict(rank=i,baseline=fp,after_clean=copy.deepcopy(fp),fresh_request_after_clean=True,all_finite=True) for i in (0,1)])
        self.assertTrue(registration_recovery(r,p,**kw))
        mutations=[lambda p:p.update(owner='other'),lambda p:p.update(generation=1),lambda p:p.update(deployment_sha256='x'*64),
          lambda p:p['ranks'].pop(),lambda p:p['ranks'][1].update(rank=0),lambda p:p['ranks'][0].update(after_clean={'logits_sha256':['f'*64]}),
          lambda p:p['ranks'][0].update(fresh_request_after_clean=False),lambda p:p['ranks'][0].update(all_finite=False)]
        for mutate in mutations:
            bad=copy.deepcopy(p);mutate(bad)
            with self.assertRaises(ValueError):registration_recovery(r,bad,**kw)
