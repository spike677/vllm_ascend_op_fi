import asyncio
import copy
import types
import unittest
from dcatpfi_tools.b3_control import Control,Ingress,OtherControllerPaused,checked
from fault_injection.b3.recipes import RECIPES,recipe


class Backend:
    def __init__(self,members=(8,10,12,14)):
        self.members=members;self.calls=[];self.owners={r:None for r in members}
        self.reject=set();self.timeout=False;self.missing=False
        self.pauses=self.resumes=0;self.pause_error=None;self.modes={r:'daily' for r in members}
        self.boot_ids={r:'boot-'+str(r) for r in members}
    async def pause(self):
        self.pauses+=1
        if self.pause_error:raise self.pause_error
    async def resume(self):self.resumes+=1
    async def rpc(self,action,payload):
        self.calls.append(action)
        if self.timeout and action=='enable':raise TimeoutError('RPC_TIMEOUT')
        rows=[]
        for rank in self.members:
            ok=True
            if action=='bootstrap':
                value={'mode':self.modes[rank],'boot_id':self.boot_ids[rank],'recipes':{n:dict(supported=True,recipe=recipe(n)[0],recipe_sha256=recipe(n)[1]) for n in RECIPES}}
            elif action=='enable':
                ok=rank not in self.reject and self.owners[rank] is None
                if ok:self.owners[rank]=payload['owner']
                value={}
            elif action in ('clean','rollback_if_owner'):
                if self.owners[rank]==payload['owner']:self.owners[rank]=None
                value=dict(audit={'owner':self.owners[rank],'recovery_required':False})
            else:value={}
            row=dict(ok=ok,rank=rank,value=value)
            if 'contract' in payload:
                c=payload['contract'];row['contract']=dict(call_id=c['call_id'],boot_id=self.boot_ids[rank],
                                                         mode=self.modes[rank],recipe_sha256=c['recipe_sha256'])
            rows.append(row)
        return rows[:-1] if self.missing and action=='enable' else rows
    def control(self):return Control(self.rpc,self.pause,self.resume,members=self.members)


class ControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_mixed_modes_refused_before_cached_bootstrap_or_enable(self):
        b=Backend();b.modes[10]='acceptance';c=b.control()
        with self.assertRaisesRegex(RuntimeError,'MODE_RANK_MISMATCH'):await c.command('list')
        self.assertIsNone(c.catalogue);self.assertNotIn('enable',b.calls)

    async def test_success_reply_with_changed_boot_cannot_grant_enable(self):
        b=Backend();c=b.control();await c.bootstrap();b.boot_ids[10]='new-worker'
        result=await c.command('enable',dict(name='b3.row18.norm_output',owner='one'))
        self.assertEqual(result['exit_code'],5)
        self.assertIn('REPLY_IDENTITY_MISMATCH',result['code'])
        self.assertTrue(result['recovery_required'])
        self.assertTrue(c.gate.quarantined)

    async def test_bootstrap_cached_and_two_modes(self):
        b=Backend();c=b.control()
        await asyncio.gather(c.command('list'),c.command('list'))
        await c.command('inspect',dict(name='b3.row18.norm_output'))
        self.assertEqual(b.calls,['bootstrap']);self.assertFalse((await c.bootstrap())['qualification_granted'])
        with self.assertRaises(ValueError):Control(b.rpc,b.pause,b.resume,members=(0,0))
        with self.assertRaises(ValueError):Control(b.rpc,b.pause,b.resume,members=(0,1),mode='other')

    async def test_transient_no_pause_and_persistent_repeated_enable_business_continues(self):
        b=Backend();c=b.control()
        for name in ('b3.row18.norm_output','b3.row14.key_integer_quant.token_post'):
            self.assertEqual((await c.command('enable',dict(name=name,owner='one')))['exit_code'],0)
            refused=await c.command('enable',dict(name=name,owner='two'))
            self.assertEqual(refused['exit_code'],4);self.assertTrue(refused['state_unchanged'])
            async with c.gate.request():self.assertEqual(c.gate.inflight,1)
            self.assertEqual((await c.command('clean'))['exit_code'],0)
        self.assertEqual((b.pauses,b.resumes),(2,2))

    async def test_single_rank_refusal_rolls_back_only_this_owner(self):
        b=Backend();b.owners[10]='foreign';c=b.control()
        out=await c.command('enable',dict(name='b3.row14.key_integer_quant.token_post',owner='one'))
        self.assertEqual(out['exit_code'],4);self.assertTrue(out['service_healthy'])
        self.assertEqual(b.owners,{8:None,10:'foreign',12:None,14:None})
        self.assertEqual(b.resumes,1)

    async def test_missing_rank_or_timeout_isolates_no_blind_resume(self):
        for flag in ('timeout','missing'):
            b=Backend();setattr(b,flag,True);c=b.control()
            out=await c.command('enable',dict(name='b3.row14.key_integer_quant.token_post'))
            self.assertEqual(out['exit_code'],5);self.assertTrue(c.gate.quarantined)
            self.assertEqual(b.resumes,0)
            with self.assertRaisesRegex(RuntimeError,'ISOLATED'):
                async with c.gate.request():pass

    async def test_foreign_pause_not_resumed_and_unknown_pause_isolated(self):
        for error in (OtherControllerPaused('foreign'),TimeoutError('unknown')):
            b=Backend();b.pause_error=error;c=b.control()
            out=await c.command('enable',dict(name='b3.row14.key_integer_quant.token_post'))
            self.assertNotIn('enable',b.calls);self.assertEqual(b.resumes,0)
            self.assertEqual(c.gate.quarantined,isinstance(error,TimeoutError))

    async def test_concurrent_requests_and_cancelled_drain_reopens_ingress(self):
        gate=Ingress();entered=asyncio.Event();release=asyncio.Event()
        async def request():
            async with gate.request():
                if gate.inflight==2:entered.set()
                await release.wait()
        tasks=[asyncio.create_task(request()) for _ in range(2)]
        await asyncio.wait_for(entered.wait(),1)
        async def control():
            async with gate.control():raise AssertionError('must still be draining')
        task=asyncio.create_task(control());await asyncio.sleep(0)
        self.assertTrue(gate.closing);task.cancel()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertFalse(gate.closing);release.set();await asyncio.gather(*tasks)
        async with gate.control():self.assertEqual(gate.inflight,0)

    async def test_nonfinite_needs_baseline_exact_request_and_all_rank_consumer(self):
        b=Backend();c=b.control()
        def evidence(nan=0,rid='cmpl-one-0',join=True):
            return [dict(rank=r,ok=True,value={'requests':{rid:[dict(nan=nan,posinf=0,neginf=0,request_row_join=join)]}}) for r in b.members]
        status=[dict(rank=r,ok=True,value={'targets':[{'applied':1}]}) for r in b.members]
        body={'choices':[{'text':'ok'}]}
        self.assertEqual(c.nonfinite(body,evidence(),status,request_id='one',baseline_key='key'),body)
        await c.command('enable',dict(name='b3.row23.nonfinite_projection'))
        result=c.nonfinite(body,evidence(1),status,request_id='one',baseline_key='key')
        self.assertEqual(result['status'],'NONFINITE_RESULT')
        for ev in (evidence(1,rid='cmpl-onemore'),evidence(1,join=False),evidence(1)[:-1]):
            with self.assertRaises(RuntimeError):c.nonfinite(body,ev,status,request_id='one',baseline_key='key')
        with self.assertRaisesRegex(RuntimeError,'ATTRIBUTION'):
            c.nonfinite(body,evidence(1),status,request_id='one',baseline_key='unknown')


if __name__=='__main__':unittest.main()
