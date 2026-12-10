import argparse
import copy
import math
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from dcatpfi_tools.b3_effect import compare
from dcatpfi_tools.b3_effect_policy import profile
from dcatpfi_tools.b3_optional_measure import run
from dcatpfi_tools.b3_cli import parse


def scores(nll,sha='a'):
    return [dict(question=i,position=0,token_id=4,prefix_sha256=str(i),
        score=dict(status='FINITE',logprob=-nll),
        rank_scores=[dict(rank=r,logits_sha256=sha,status='FINITE',logprob=-nll) for r in (0,1)]) for i in range(1,5)]


class EffectPolicyTests(unittest.TestCase):
    def test_uncertain_recovery_is_observed_range_not_bitwise_claim(self):
        b=scores(1);p=profile(b,[1,.99,1.02],['boot'])
        result=compare(b,scores(2),scores(1.01,'other'),p)
        self.assertEqual(result['status'],'RECOVERY_WITHIN_OBSERVED_RANGE')
        self.assertAlmostEqual(result['restored_delta_nll'],.01)
        self.assertAlmostEqual(result['ppl_ratio'],math.e)
        with self.assertRaisesRegex(ValueError,'NOT_RESTORED'):compare(b,scores(2),scores(1.01,'other'))

    def test_outside_range_nonfinite_and_prefix_mismatch_not_passed(self):
        b=scores(1);p=profile(b,[1,.99,1.02],['boot'])
        self.assertEqual(compare(b,scores(2),scores(1.1),p)['status'],'RECOVERY_OUTSIDE_OBSERVED_RANGE')
        invalid=scores(1);invalid[0]['score']=dict(status='NONFINITE',logprob=None)
        self.assertEqual(compare(b,scores(2),invalid,p)['status'],'RECOVERY_OUTSIDE_OBSERVED_RANGE')
        invalid=scores(1);invalid[0]['prefix_sha256']='different'
        with self.assertRaisesRegex(ValueError,'PREFIX_CHANGED'):compare(b,scores(2),invalid,p)
        other=dict(p,reference_sha256='wrong')
        with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):compare(b,scores(2),b,other)

    def test_calibration_must_contain_measured_finite_samples(self):
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):profile(scores(1),[1,1],[])
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):profile(scores(1),[1,None,1],[])
        p=profile(scores(1),[.1,.2,.3],[])
        with self.assertRaisesRegex(ValueError,'BASELINE_NOT_IN_PROFILE'):compare(scores(1),scores(2),scores(1),p)


class OptionalEffectTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.owner=None;self.generation=0;self.calls=[];self.fail=None;self.clean_fail=False
        test=self
        class FakeMeasure:
            def __init__(self,url,root,name,policy):self.root=root;test.calls.append(('factory',policy))
            def run(self,action):
                test.calls.append(('measure',action))
                if test.fail==action:raise ValueError('measurement failed')
                return dict(status={'baseline':'BASELINE_COMPLETE','measure':'FAULT_COMPLETE','report':'RESTORED'}[action],delta_nll=1,ppl_ratio=math.e)
        self.factory=FakeMeasure

    def status(self):
        return dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(owner=self.owner,generation=self.generation,
            recipe={'name':'internal'} if self.owner else None)) for r in (0,1)])

    def request(self,action,payload):
        if action=='inspect':return dict(exit_code=0,recovery_check='finite_health')
        return self.status()

    def execute(self,args,request):
        self.calls.append(('execute',args.verb))
        if args.verb=='inject':
            if self.owner:return dict(exit_code=4,state_unchanged=True)
            self.owner='owner';self.generation+=1
        elif args.verb=='clean':
            if self.clean_fail:return dict(exit_code=5,recovery_required=True)
            self.owner=None
        return self.status()

    def action(self,verb,measure=False):
        values=argparse.Namespace(verb=verb,name='norm.output_gain',measure=measure)
        routed=argparse.Namespace(verb=verb,name='internal')
        return run(values,routed,self.request,self.execute,'http://127.0.0.1:1234',self.root,self.factory)

    def test_optional_round_trip_and_plain_path_unchanged(self):
        self.assertEqual(self.action('inject',True)['measurement']['status'],'FAULT_COMPLETE')
        self.assertEqual(self.action('clean')['measurement']['status'],'RESTORED')
        self.assertEqual([x for x in self.calls if x[0]=='measure'],[('measure','baseline'),('measure','measure'),('measure','report')])
        self.calls=[];self.action('inject');self.action('clean')
        self.assertFalse(any(x[0]=='measure' for x in self.calls))

    def test_baseline_failure_never_injects_and_fault_failure_remains_cleanable(self):
        self.fail='baseline';result=self.action('inject',True)
        self.assertTrue(result['state_unchanged']);self.assertIsNone(self.owner)
        self.assertNotIn(('execute','inject'),self.calls)
        self.fail='measure';result=self.action('inject',True)
        self.assertTrue(result['injection_completed']);self.assertEqual(result['exit_code'],5)
        self.fail=None;self.assertEqual(self.action('clean')['exit_code'],0)

    def test_other_owner_clean_is_not_blocked_or_measured_against_wrong_baseline(self):
        self.action('inject',True);self.owner='other';self.calls=[]
        result=self.action('clean')
        self.assertIsNone(self.owner);self.assertEqual(result['measurement']['status'],'NOT_RUN')
        self.assertFalse(any(x[0]=='measure' for x in self.calls))

    def test_clean_failure_does_not_measure_or_claim_recovery(self):
        self.action('inject',True);self.clean_fail=True;self.calls=[]
        result=self.action('clean')
        self.assertTrue(result['recovery_required']);self.assertFalse(any(x[0]=='measure' for x in self.calls))

    def test_duplicate_inject_does_not_run_baseline_under_fault(self):
        self.owner='existing';result=self.action('inject',True)
        self.assertEqual(result['exit_code'],4);self.assertFalse(any(x[0]=='measure' for x in self.calls))

    def test_bad_checkpoint_never_blocks_standard_clean(self):
        self.action('inject',True)
        pointer=next((self.root/'measurements').glob('*.json'))
        pointer.write_text('{broken')
        result=self.action('clean')
        self.assertIsNone(self.owner)
        self.assertEqual(result['measurement']['reason'],'B3_MEASURE_CHECKPOINT_UNREADABLE')

    def test_disk_failure_after_inject_reports_actual_active_state(self):
        with patch('dcatpfi_tools.b3_optional_measure.store',side_effect=OSError('disk full')):
            result=self.action('inject',True)
        self.assertEqual(result['exit_code'],5)
        self.assertTrue(result['injection_completed'])
        self.assertEqual(self.owner,'owner')
        self.assertEqual(self.action('clean')['exit_code'],0)

    def test_parse_measure_on_inject_only(self):
        self.assertTrue(parse(['inject','norm.output_gain','--measure']).measure)
        with self.assertRaises(SystemExit):parse(['query','norm.output_gain','--measure'])


if __name__=='__main__':unittest.main()
