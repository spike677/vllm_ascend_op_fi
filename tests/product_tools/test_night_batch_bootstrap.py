import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools/overnight_20261203'))
from range_batch_bootstrap import profile, run_canaries, SECOND_CANARY
from range_evidence import invalid_batch_attempt, INVALID_BATCH_WINDOW


class BatchBootstrapTests(unittest.TestCase):
    def test_serial_completion_and_distinct_prompts(self):
        trace=[]
        def send(p):
            trace.extend([('start',p),('end',p)])
            return p
        self.assertEqual(run_canaries(send,'first'), ['first',SECOND_CANARY])
        self.assertEqual(trace,[('start','first'),('end','first'),('start',SECOND_CANARY),('end',SECOND_CANARY)])
        with self.assertRaises(ValueError):run_canaries(send,SECOND_CANARY)

    def test_flat_duplicate_short_long_boolean_and_unknown_tokens_refused(self):
        for tokens in ([1,2], [[1,2]], [[1,2],[1,2]], [[1],[2,3]],
                       [[1,2],[2]*1025], [[1,True],[2,3]], [[1,2],[-1,3]]):
            with self.subTest(tokens=str(tokens)[:50]), self.assertRaises(ValueError):profile(tokens)
        actual=[[1,2],[3,4]];result=profile(actual);actual[0][0]=99
        self.assertEqual(result['quant.batch_shared_scale']['canary_prompts'],[[1,2],[3,4]])

    def test_only_reviewed_noninjecting_harness_failure_can_be_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            w=Path(tmp)/INVALID_BATCH_WINDOW;p=w/'service/result.json';p.parent.mkdir(parents=True)
            code='CONTINUOUS_BOUNDED_TOKEN_PROMPTS_REQUIRED'
            row=dict(status='STRUCTURED_ENABLE_REFUSAL',enable=dict(exit_code=4,refusal_codes=[code],refusals=[dict(rank=r,code=code) for r in (0,1)]),audit=[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)],readiness_after_clean=dict(ready=True,recovery_required=False))
            item=dict(mechanism='quant.batch_shared_scale',path=str(p))
            p.write_text(json.dumps(row));self.assertTrue(invalid_batch_attempt(w,item))
            self.assertTrue(invalid_batch_attempt(w,dict(item,path='/evidence/result.json')))
            with self.assertRaises(ValueError):invalid_batch_attempt(w,dict(item,path='/evidence/../../escape'))
            self.assertFalse(invalid_batch_attempt(w.parent/'other',item))
            self.assertFalse(invalid_batch_attempt(w,dict(item,mechanism='18.api_half')))
            p.write_text(json.dumps(dict(row,recovery_error="ValueError('CONCURRENT_CONTROL_GROUP_MISMATCH')",stop_service=True)))
            self.assertTrue(invalid_batch_attempt(w,item))
            for changed in (dict(fault=[{}]),dict(audit=[]),dict(recovery_error='unknown'),dict(enable={'exit_code':5})):
                p.write_text(json.dumps(dict(row,**changed)))
                with self.assertRaises(ValueError):invalid_batch_attempt(w,item)
            with self.assertRaises(ValueError):invalid_batch_attempt(w,dict(item,path=str(w.parent/'escape')))

if __name__=='__main__':unittest.main()
