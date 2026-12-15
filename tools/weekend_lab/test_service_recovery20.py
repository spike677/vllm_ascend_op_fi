"""State recovery is scoped to the two development profiles and needs all evidence."""
import unittest
from copy import deepcopy
from service_recovery20 import BLUE, check_clean, check_output


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.identity=[dict(rank=r,tp=[2,5],prefix=True,profile='q4-tp2',hardware='Ascend910B4')
                       for r in (2,5)]
        self.end=dict(identity=self.identity,active_key=None,inflight=0,ranks=[
            dict(rank=r,ok=True,value=dict(owner=None,report=dict(idle=True,pins=0))) for r in (2,5)])
        reset=dict(success=True,active_sequences=0,batch_queue=0,requests=0,has_work=False,duplicates=0,
                   aliases=0,live_old_readers=0,reusable_old_blocks=0)
        proof=dict(resume_allowed=True,prefix_reset_verified=True)
        ranks=[]
        for r in (2,5):
            final=dict(physical_recovery=[dict(bytes=8,before_sha256=c*64,restored_sha256=c*64)
                                          for c in 'ab'],persistent_writes=1,persistent_sha256=['1'*64,'2'*64])
            ranks.append(dict(rank=r,ok=True,restored=True,bytes_verified=True,idle_audit=True,
                              report=dict(idle=True,pins=0),synchronized=True,active_readers=0,
                              pending_outputs=0,pending_streams=0,leases=0,bindings=0,owners=0,hooks=0,final=final))
        self.close=dict(recovery_proven=True,exit_code=0,active_key=None,ranks=ranks,
                        evidence=dict(applied=dict(proof=proof,engine=dict(prefix_reset=reset))))
        self.base=dict(prompts=['p'],tokens=[[1]],text=['a'])
        self.off=dict(prompts=['p'],tokens=[[2]],text=['b'])

    def test_reject_incomplete_evidence(self):
        check_clean(self.close,self.end,True)
        for change in (
            lambda c:c['ranks'].pop(),
            lambda c:c['ranks'][0]['final']['physical_recovery'].pop(),
            lambda c:c['ranks'][1]['final']['physical_recovery'][1].update(restored_sha256='c'*64),
            lambda c:c['ranks'][0]['final']['physical_recovery'][1].update(restored_sha256='',before_sha256=''),
            lambda c:c['ranks'][1].update(hooks=1),lambda c:c['ranks'][0].update(pending_outputs=1),
            lambda c:c['ranks'][0].update(leases=1),lambda c:c['ranks'][0].update(bindings=1),
            lambda c:c['evidence']['applied']['proof'].update(prefix_reset_verified=False),
            lambda c:c['evidence']['applied']['engine']['prefix_reset'].update(reusable_old_blocks=1),
        ):
            evidence=deepcopy(self.close)
            change(evidence)
            with self.assertRaises(ValueError):
                check_clean(evidence,self.end,True)
        bad=deepcopy(self.end)
        bad['identity'][0]['tp'].append(6)
        with self.assertRaises(ValueError):
            check_clean(self.close,bad,True)

    def test_single_difference_only_for_recorded_development_profiles(self):
        for profile,image in BLUE.items():
            for rank in self.identity:
                rank['profile']=profile
            result=check_output(self.base,self.off,self.identity,image,development=True)
            self.assertTrue(result['off_token_difference'] and result['off_text_difference'])
            self.assertEqual(result['recovery_result'],'state_verified')
            for dev,im in [(False,image),(True,'unverified')]:
                with self.assertRaisesRegex(ValueError,'STRICT_RECOVERY'):
                    check_output(self.base,self.off,self.identity,im,development=dev)
            self.assertEqual(check_output(self.base,self.base,self.identity,image)['recovery_result'],'exact_tokens')

    def test_abnormal_fresh_response_is_not_a_drift(self):
        for changes in [dict(tokens=[[]]),dict(tokens=[[float('nan')]]),dict(prompts=['q']),
                        dict(text=['NaN']),dict(text=['inf']),dict(text=['\ufffd'])]:
            with self.assertRaises(ValueError):
                check_output(self.base,{**self.off,**changes},self.identity,BLUE['q4-tp2'],development=True)
