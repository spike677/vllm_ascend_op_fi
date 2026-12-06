import copy,unittest
from rc1_survey_policy import classify

class SurveyPolicyTests(unittest.TestCase):
    def setUp(self):
        self.audit=dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(owner=None,recovery_required=False,**{k:0 for k in ('active_hooks','method_pins','snapshots','pending','kv_leases','native_regions','hccl_state','hccl_buffer_bytes')})) for r in (0,1)])
        self.failure=dict(active=False,failure='ValueError: B3_TRACE_REVIEW_INCOMPLETE')
        self.summaries=[dict(identity=dict(rank=r),capacity_exhausted=False) for r in (0,1)]
    def test_clean_reference_failure_continues_without_retry(self):
        self.assertEqual(classify(self.failure,self.audit,[0,1],self.summaries,['REFERENCE_MISMATCH'])[0],'CONTINUE')
    def test_shared_unknown_restore_capacity_never_continue(self):
        for failure,summaries,errors,audit in [
            (dict(self.failure,active=True),self.summaries,['REFERENCE_MISMATCH'],self.audit),
            (self.failure,[dict(s,capacity_exhausted=True) for s in self.summaries],['REFERENCE_MISMATCH'],self.audit),
            (self.failure,self.summaries,['RESTORE_MISMATCH'],self.audit),
            (dict(self.failure,failure='RuntimeError: DISPATCH_ERROR'),self.summaries,[],self.audit),
            (self.failure,self.summaries,['REFERENCE_MISMATCH'],dict(self.audit,ranks=self.audit['ranks'][:1])),
            (self.failure,self.summaries[:1],['REFERENCE_MISMATCH'],self.audit)]:
            self.assertEqual(classify(failure,audit,[0,1],summaries,errors)[0],'PAUSE')

if __name__=='__main__':unittest.main()
