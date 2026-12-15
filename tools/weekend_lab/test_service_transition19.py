"""CPU model of the control boundary, with the existing host as the caller."""
from dataclasses import replace
import unittest

from dcatpfi_tools.scheduler_control import SchedulerControl
from dcatpfi_tools.service_transition_evidence import Transition, complete


class Engine:
    def __init__(self):
        self.paused=False
        self.timeout=False
        self.resume_calls=0
        self.pause_calls=0
        self.order=[]

    def get(self,path):
        assert path=='/is_paused'
        return {'is_paused':self.paused}

    def post(self,path,data):
        if path=='/pause?mode=wait&clear_cache=false':
            self.pause_calls+=1
            self.paused=True
            if self.timeout:raise TimeoutError('simulated pause timeout')
            self.order.append('drained')
            return dict(status='paused')
        assert path=='/resume'
        self.order.append('resumed')
        self.resume_calls+=1
        self.paused=False
        return dict(status='resumed')


def evidence(ctx,stage):
    stamp=ctx.stamp()|dict(stage=stage)
    data=dict(stamp,mode='wait',pause_acquired=True,exclusive_control=True,
        admission_closed=True,paused=True,wait_complete=True,has_work=False,batch_queue=0,
        active_sequences=0,async_results=0,prefix_reset=dict(success=True,reset_external=False,
            reset_running_requests=False,reusable_old_blocks=0,live_old_readers=0))
    ranks=[]
    for i in ctx.ranks:
        r=dict(stamp,rank=i,async_scheduling=True,synchronized=True,active_readers=0,
               pending_streams=0,pending_outputs=0,ready=True,local_cache_isolated=True)
        if stage=='applied' and ctx.action=='enable':
            r.update(binding_verified=True,armed=True)
        if stage=='no_write':
            r.update(no_write_proven=True,prior_state_intact=True)
        if stage=='rolled_back' or (stage=='applied' and ctx.action=='disable'):
            r.update(bytes_verified=True,restored=True,idle_audit=True,leases=0,bindings=0,owners=0,hooks=0)
        ranks.append(r)
    return data,ranks


class Transitions(unittest.TestCase):
    def setUp(self):
        self.ctx=Transition('replica',1,'suite',(0,1),True,True,False,'enable')
        self.engine=Engine()
        self.control=SchedulerControl(self.engine)

    def run_callback(self,ctx=None,*,apply=None,refusal=None):
        ctx=ctx or self.ctx
        def callback():
            self.assertTrue(self.engine.paused)
            proof=complete(ctx,*evidence(ctx,'drained'),stage='drained')
            self.assertFalse(proof['resume_allowed'])
            ev=evidence(ctx,'applied')
            if apply:apply(*ev)
            complete(ctx,*ev,stage='applied')
            self.engine.order.append(ctx.action)
            return dict(exit_code=0)
        def recover():
            if not refusal:return False
            receipt=complete(ctx,*evidence(ctx,refusal),stage=refusal)
            return receipt if receipt['resume_allowed'] else False
        return self.control.dispatch(ctx.action,callback,safe_refusal=recover)

    def test_activate_clean_reopen(self):
        for generation in (1,2):
            for action in ('enable','disable'):
                r=self.run_callback(replace(self.ctx,generation=generation,action=action))
                self.assertTrue(r['service_healthy'])
                self.assertEqual(self.engine.order[-3:],['drained',action,'resumed'])
        self.assertEqual(self.engine.resume_calls,4)

    def test_stale_or_missing_rank(self):
        ctx=replace(self.ctx,ranks=tuple(range(8)))
        for change in (dict(generation=0),dict(rank=1),dict(owner='other'),dict(service='elsewhere'),
                       dict(action='disable'),dict(stage='applied'),dict(synchronized=None),
                       dict(async_scheduling=False),dict(ready=False)):
            e,r=evidence(ctx,'drained')
            r[0].update(change)
            with self.assertRaises(ValueError):complete(ctx,e,r,stage='drained')
        with self.assertRaises(ValueError):complete(ctx,e,r[:-1],stage='drained')

    def test_only_complete_drain(self):
        for change in (dict(active_sequences=1),dict(batch_queue=1),dict(async_results=1),
                       dict(wait_complete=False),dict(exclusive_control=None),dict(has_work=True),
                       dict(mode='keep'),dict(admission_closed=False),dict(pause_acquired=False)):
            e,r=evidence(self.ctx,'drained')
            with self.assertRaises(ValueError):complete(self.ctx,e|change,r,stage='drained')
        for k in ('pending_streams','active_readers','pending_outputs'):
            e,r=evidence(self.ctx,'drained')
            r[0][k]=1
            with self.assertRaises(ValueError):complete(self.ctx,e,r,stage='drained')

    def test_negative_identity(self):
        for change in (dict(prefix=None),dict(ranks=(0,0)),dict(external=True),dict(owner='')):
            with self.assertRaises(ValueError):replace(self.ctx,**change)

    def test_no_other_resume(self):
        self.engine.paused=True
        r=self.run_callback()
        self.assertEqual(self.engine.resume_calls,0)
        self.assertNotEqual(r['exit_code'],0)

    def test_pause_timeout(self):
        self.engine.timeout=True
        r=self.run_callback()
        self.assertTrue(r['pause_uncertain'] and r['recovery_required'])
        self.assertEqual(self.engine.resume_calls,0)

    def test_refusal_verified_no_write(self):
        def refuse(*unused):raise ValueError('rank 1 refused')
        r=self.run_callback(apply=refuse,refusal='no_write')
        self.assertEqual(r['exit_code'],4)
        self.assertTrue(r['state_unchanged'] and r['service_healthy'])
        self.assertEqual(self.engine.resume_calls,1)

    def test_timeout_verified_rollback(self):
        def fail(*unused):raise TimeoutError('timeout at rank 1')
        r=self.run_callback(apply=fail,refusal='rolled_back')
        self.assertTrue(r['service_healthy'] and not r['recovery_required'])
        self.assertFalse(r['state_unchanged'])
        self.assertEqual(self.engine.resume_calls,1)

    def test_cache_or_restoration_missing(self):
        ctx=replace(self.ctx,action='disable')
        for change in (dict(bytes_verified=False),dict(leases=1),dict(owners=1),dict(hooks=1),
                       dict(local_cache_isolated=False),dict(idle_audit=False)):
            e,r=evidence(ctx,'applied')
            r[-1].update(change)
            with self.assertRaises(ValueError):complete(ctx,e,r,stage='applied')
        for k,v in [('success',False),('reset_external',True),('reset_running_requests',True),
                    ('live_old_readers',1),('reusable_old_blocks',1)]:
            e,r=evidence(ctx,'applied')
            e['prefix_reset'][k]=v
            with self.assertRaises(ValueError):complete(ctx,e,r,stage='applied')

    def test_unknown_cache_quarantined(self):
        r=self.run_callback(apply=lambda e,w:e.pop('prefix_reset'))
        self.assertTrue(r['recovery_required'] and self.engine.paused)
        self.assertEqual(self.engine.resume_calls,0)

    def test_cache_disabled_and_sync(self):
        ctx=replace(self.ctx,prefix=False)
        e,r=evidence(ctx,'applied')
        del e['prefix_reset']
        for w in r:w['async_scheduling']=False
        self.assertTrue(complete(ctx,e,r,stage='applied')['resume_allowed'])


if __name__=='__main__':unittest.main()
