import unittest
from dcatpfi_tools.scheduler_control import SchedulerControl


class Engine:
    def __init__(self): self.paused=False; self.calls=[]
    def get(self,path):
        assert path=='/is_paused'
        return dict(is_paused=self.paused)
    def post(self,path,payload):
        self.calls.append(path)
        if path=='/pause?mode=wait&clear_cache=false':
            self.paused=True
            return dict(status='paused')
        assert path=='/resume'
        self.paused=False
        return dict(status='resumed')


class SchedulerControlTests(unittest.TestCase):
    def test_real_engine_wait_surrounds_control_and_never_aborts_or_clears(self):
        engine=Engine();control=SchedulerControl(engine)
        def callback():
            self.assertTrue(engine.paused)
            return dict(exit_code=0)
        self.assertEqual(control.dispatch('enable',callback,safe_refusal=lambda:False)['exit_code'],0)
        self.assertEqual(engine.calls,['/pause?mode=wait&clear_cache=false','/resume'])
        self.assertFalse(engine.paused)

    def test_foreign_pause_is_never_adopted_or_resumed(self):
        engine=Engine();engine.paused=True;control=SchedulerControl(engine)
        out=control.dispatch('enable',lambda:self.fail('must not install'),safe_refusal=lambda:True)
        self.assertEqual(out['exit_code'],4);self.assertEqual(engine.calls,[])

    def test_failed_control_stays_paused_until_successful_clean(self):
        engine=Engine();control=SchedulerControl(engine)
        out=control.dispatch('enable',lambda:dict(exit_code=5),safe_refusal=lambda:False)
        self.assertTrue(out['scheduler_paused']);self.assertTrue(engine.paused)
        out=control.dispatch('disable',lambda:dict(exit_code=0),safe_refusal=lambda:False)
        self.assertEqual(out['exit_code'],0);self.assertFalse(engine.paused)

    def test_exit4_requires_rollback_evidence_before_resume(self):
        for safe in (False,True):
            engine=Engine();control=SchedulerControl(engine)
            control.dispatch('enable',lambda:dict(exit_code=4),safe_refusal=lambda:safe)
            self.assertEqual(engine.paused,not safe)

    def test_transport_error_after_pause_never_claims_success_or_resumes(self):
        engine=Engine();control=SchedulerControl(engine)
        original=engine.post
        def fail(path,payload):original(path,payload);raise TimeoutError('connection lost')
        engine.post=fail
        out=control.dispatch('enable',lambda:self.fail(),safe_refusal=lambda:True)
        self.assertEqual(out['exit_code'],5);self.assertTrue(out['pause_uncertain'])
        self.assertTrue(engine.paused)

    def test_query_does_not_pause(self):
        engine=Engine();control=SchedulerControl(engine)
        self.assertEqual(control.dispatch('status',lambda:dict(exit_code=0),safe_refusal=lambda:False),dict(exit_code=0))
        self.assertEqual(engine.calls,[])
