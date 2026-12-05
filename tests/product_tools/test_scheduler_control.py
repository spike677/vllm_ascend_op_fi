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


class SchedulerRejectionTests(unittest.TestCase):
    def test_preflight_observer_rejection_does_not_pause(self):
        from dcatpfi_tools.scheduler_control import DeploymentControlRefused
        engine=Engine();control=SchedulerControl(engine)
        def select():raise DeploymentControlRefused('select',[dict(rank=r,status='REFUSED',reason='SUITE_PREVIOUS_OBSERVER_OR_WRAPPER_REMAINS') for r in (0,1)],2)
        result=control.dispatch('enable',lambda:self.fail('provider must not be entered'),safe_refusal=lambda:False,preflight=select)
        self.assertEqual(result['exit_code'],4);self.assertTrue(result['service_healthy']);self.assertTrue(result['state_unchanged'])
        self.assertEqual(engine.calls,[])
    def test_preflight_missing_or_dirty_rank_never_claims_safe(self):
        from dcatpfi_tools.scheduler_control import DeploymentControlRefused
        for rows in ([dict(rank=0,status='REFUSED',reason='SUITE_PREVIOUS_OBSERVER_OR_WRAPPER_REMAINS')],
                     [dict(rank=r,status='REFUSED',reason='SUITE_PREVIOUS_RUNTIME_NOT_RELEASED') for r in (0,1)]):
            self.assertFalse(DeploymentControlRefused('select',rows,2).prewrite_idle_proven)
    def test_repeat_inject_does_not_pause_or_resume_foreign_controller(self):
        engine=Engine();control=SchedulerControl(engine)
        result=control.unchanged_refusal('PRODUCT_SESSION_ALREADY_ACTIVE')
        self.assertTrue(result['service_healthy']);self.assertEqual(engine.calls,[])
        engine.paused=True
        result=control.unchanged_refusal('PRODUCT_SESSION_ALREADY_ACTIVE')
        self.assertFalse(result['service_healthy']);self.assertTrue(engine.paused);self.assertEqual(engine.calls,[])
    def test_unknown_callback_exception_keeps_owned_pause(self):
        engine=Engine();control=SchedulerControl(engine)
        def callback():raise TimeoutError('rank not responding')
        result=control.dispatch('enable',callback,safe_refusal=lambda:False)
        self.assertEqual(result['exit_code'],5);self.assertTrue(engine.paused);self.assertTrue(result['recovery_required'])
    def test_safe_exception_retains_original_error_and_releases_pause(self):
        engine=Engine();control=SchedulerControl(engine)
        def callback():raise ValueError('original refusal')
        result=control.dispatch('enable',callback,safe_refusal=lambda:dict(state_unchanged=True,all_rank_idle=[0,1]))
        self.assertEqual(result['error'],'original refusal');self.assertFalse(engine.paused);self.assertTrue(result['state_unchanged']);self.assertTrue(result['service_healthy'])
    def test_isolation_display_gives_clean_or_restart(self):
        from dcatpfi_tools.display_renderer import render
        for action,expected in [('clean','执行 dcat'),('restart_service','重启服务')]:
            text=render('inject',dict(exit_code=5,error='timeout',scheduler_paused=True,recovery_action=action),name='row14')
            self.assertIn('服务已暂停',text);self.assertIn(expected,text)
        text=render('inject',dict(exit_code=4,error='DEPLOYMENT_CONTROL_REFUSED:[]',state_unchanged=True,service_healthy=True))
        self.assertIn('未改动状态，服务可继续',text)
