import json,tempfile,types,unittest,os,sys
from pathlib import Path
from unittest.mock import patch
# These are pure adapter tests. Linux locking is exercised by server preflight;
# no Windows test may instantiate an executor or pretend a flock succeeded.
if os.name=='nt':
    with patch.dict(sys.modules,{'fcntl':types.SimpleNamespace()}):
        from rc1_profile_executor import AcceptanceBatch,AcceptanceVision,AcceptanceLong,AcceptanceMixed
        from rc1_acceptance_executor import AcceptanceExecutor
        from server_executor import Executor
        from rc1_daily_executor import DailyMixed
else:
    from rc1_profile_executor import AcceptanceBatch,AcceptanceVision,AcceptanceLong,AcceptanceMixed
    from rc1_acceptance_executor import AcceptanceExecutor
    from server_executor import Executor
    from rc1_daily_executor import DailyMixed

class ProfileAcceptanceTests(unittest.TestCase):
    def test_daily_comparison_uses_daily_executor_and_restores_questions(self):
        x=object.__new__(DailyMixed);x.mode='daily';x.plan=dict(questions=['original'])
        item=dict(profile='b8',questions=['q'+str(i) for i in range(8)])
        def checked(executor,value):
            self.assertIs(executor,x)
            self.assertEqual(x.profile,'b8');self.assertEqual(x.plan['questions'],item['questions'])
            raise ValueError('TEST_DAILY_STOP')
        with patch.object(Executor,'run_item',side_effect=checked):
            with self.assertRaisesRegex(ValueError,'TEST_DAILY_STOP'):x.run_item(item)
        self.assertEqual(x.plan['questions'],['original'])
        x.mode='acceptance'
        with self.assertRaisesRegex(ValueError,'DAILY_COMPARISON_MODE'):x.run_item(item)

    def test_mixed_routes_preserve_profile_and_restore_questions_on_failure(self):
        x=object.__new__(AcceptanceMixed);x.plan=dict(questions=['original'])
        for profile in ('text','vision','b8','8k','communication'):
            item=dict(profile=profile,questions=['q'+str(i) for i in range(8)])
            def checked(value):
                self.assertEqual(x.plan['questions'],item['questions'])
                self.assertEqual(x.profile,profile)
                groups=x.cycle_questions(x.plan['questions'])
                self.assertEqual(len(groups),2 if profile=='b8' else 8)
                raise ValueError('TEST_ITEM_FAILURE')
            with patch.object(AcceptanceExecutor,'run_item',side_effect=checked):
                with self.assertRaisesRegex(ValueError,'TEST_ITEM_FAILURE'):x.run_item(item)
            self.assertEqual(x.plan['questions'],['original'])
        with self.assertRaisesRegex(ValueError,'UNREVIEWED_PROFILE'):
            x.run_item(dict(profile='unknown',questions=[]))

    def test_batch_both_owners_preserve_all_eight_inputs(self):
        x=object.__new__(AcceptanceBatch);questions=['q'+str(i) for i in range(8)]
        cycles=x.cycle_questions(questions)
        self.assertEqual(cycles,[questions,questions]);cycles[0].pop()
        self.assertEqual(len(cycles[1]),8);self.assertEqual(len(questions),8)
        with self.assertRaises(ValueError):x.cycle_questions(questions[:7])

    def test_visual_reset_failure_never_reaches_business_request(self):
        x=object.__new__(AcceptanceVision);x.url='http://local';x.begin=lambda *args:None;x.end=lambda:None
        bad=types.SimpleNamespace(status=500,read=lambda:b'reset failed')
        class Reply:
            def __enter__(self):return bad
            def __exit__(self,*a):pass
        with patch('urllib.request.urlopen',return_value=Reply()),patch.object(Executor,'post',side_effect=AssertionError('business sent')):
            with self.assertRaisesRegex(ValueError,'RESET_FAILED'):x.post('/v1/chat/completions',dict(request_id='r'))

    def test_long_threshold_uses_actual_tokenizer_usage(self):
        x=object.__new__(AcceptanceLong)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for count,valid in [(4096,False),(4097,True),(8188,True),(8189,False)]:
                def generated(*args):
                    (p/'req.json').write_text(json.dumps(dict(request=dict(max_tokens=4),response=dict(usage=dict(prompt_tokens=count)))))
                    return {'hashes':[]}
                with patch.object(Executor,'generate',side_effect=generated):
                    if valid:x.generate(p,'req','x'*100000,4,0)
                    else:
                        with self.assertRaisesRegex(ValueError,'THRESHOLD'):x.generate(p,'req','x'*100000,4,0)

if __name__=='__main__':unittest.main()
