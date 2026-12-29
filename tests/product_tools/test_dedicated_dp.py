"""Counterexamples for the real paired coordinator with two simulated core clients."""
import asyncio
from contextlib import contextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from dcatpfi_tools import service_dedicated as dp
from dcatpfi_tools.service_dedicated_gate import save
from fault_injection.b3.service_catalogue import PATCH_CAST
from test_replica_switch import Pair, targets


@contextmanager
def locked(root,exclusive):
    assert exclusive
    yield True


class Engines:
    def __init__(self,folder,error):
        self.pair=Pair()
        self.error=error
        self.paused=False
        self.calls=[]
        self.front={'engines':(0,1), 'api_count':2}
        self.client=self
        self.engine=NS(engine_core=self)
        self.args=None
        self.members=(0,1)
        self.identity=list(targets(self.pair.census,self.pair.modules)[0].values())
        self.boots={str(x['rank']):x['boot'] for x in self.identity}
        save(folder/'open',dict(run=self.pair.ctx.service))
        self.gate=NS(root=folder,index=0,local=self,confirm=self.confirm,abort=self.abort,
                     inflight=0,quarantined=False)

    async def confirm(self,*a):
        return {i:dict(accepted=7) for i in self.pair.census['apis']}

    def abort(self,why):
        self.gate.quarantined=True

    async def rpc(self,stage,**payload):
        assert stage=='status'
        rows = [dict(binding=list(b.key) if b.key else None,
                     encoder=dict(request_inputs=0,caches=dict(encoder_outputs=0)),
                     synchronized=True) for b in self.pair.modules.values()]
        if self.error=='late_reader' and 'resume_scheduler' in self.calls:
            rows[-1]['encoder']['request_inputs']=1
        return rows

    async def call_utility_all_async(self,method,*args):
        self.calls.append(method if method!='collective_rpc' else args[2][0])
        if method=='is_scheduler_paused':
            return [self.paused,self.paused or self.error=='foreign']
        if method=='is_running':
            return [True,True]
        if method=='has_work':
            if self.error=='unknown_busy':
                return [False,None]
            if self.error=='busy':
                return [True,True]
            if self.error=='finishing':
                return [self.calls.count(method)==1,self.calls.count(method)<3]
            return [False,False]
        if method=='pause_generation':
            assert args==('wait',False)
            self.paused=True
        if method=='resume_scheduler':
            self.paused=False
            if self.error=='late_max':
                raise TimeoutError('MAX_TIMEOUT')
        if method=='reset_prefix_cache':
            assert args==(False,False)
            return [True,self.error!='prefix']
        if method!='collective_rpc':
            return [None,None]
        step,data=args[2]
        out=[]
        for rank,b in self.pair.modules.items():
            stamp=data['stamp']
            row=dict(stamp,stage=step,boot=self.boots[str(rank)],engine=rank,rank=rank,
                     name=PATCH_CAST,site=self.pair.site,operation=data['operation'],ok=True,
                     synchronized=True,encoder=dict(request_inputs=0,caches={'encoder_outputs':0}))
            if self.error==step and rank==1:
                row.update(ok=False,refused=True,error='declined')
            elif step in ('drained','applied','rolled_back'):
                row.update(b.step(step,stamp,PATCH_CAST))
                row.update(permit=data['permit'],witness=data['witnesses'][str(rank)])
            elif step=='no_write':
                row.update(no_write_proven=True)
            elif b.key:
                row.update(binding_verified=b.matches())
            else:
                row.update(b.audit())
            if step=='verify' and self.error=='cache' and rank:
                row['encoder']['caches']['encoder_outputs']=1
            row['binding']=list(b.key) if b.key else None
            out.append([row])
        return out[:1] if self.error=='missing' else out


class DedicatedTests(unittest.IsolatedAsyncioTestCase):
    async def attempt(self,root,error,api_count=2):
        e=Engines(root,error)
        e.front['api_count']=api_count
        if api_count==1:
            e.pair.census.update(apis=[0],api_count=1)
            del e.pair.census['api_roster'][1]
        c=dp.PairedControl(e.gate,e.pair.census)
        with patch.object(dp,'lease',locked),patch.object(dp,'frontend',return_value=e.front):
            ev=dict(site=e.pair.site,discovery={str(r):dict(witness='w') for r in (0,1)},permit='x')
            reply=await c.switch(e.pair.ctx,PATCH_CAST,ev,0)
            if not error:
                self.assertEqual(reply['exit_code'],0,reply)
                self.assertTrue(all(b.matches() for b in e.pair.modules.values()))
                c.generation=e.pair.ctx.generation
                reply=await c.command('clean',dict(expected=c.current))
        return e,c,reply

    async def test_clean_holds_both_groups_until_independent_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            e=Engines(root,None)
            e.front['api_count']=1
            e.pair.census.update(apis=[0],api_count=1)
            del e.pair.census['api_roster'][1]
            c=dp.PairedControl(e.gate,e.pair.census)
            base=e.call_utility_all_async
            async def pending(method,*args):
                rows=await base(method,*args)
                if method=='collective_rpc' and args[2][0]=='applied':
                    rows[0][0].update(ok=False,restart_required=True)
                return rows
            with patch.object(dp,'lease',locked),patch.object(dp,'frontend',return_value=e.front):
                ev=dict(site=e.pair.site,discovery={str(r):dict(witness='w') for r in (0,1)},permit='x')
                enabled=await c.switch(e.pair.ctx,PATCH_CAST,ev,0)
                self.assertEqual(enabled['exit_code'],0)
                c.generation=e.pair.ctx.generation
                e.calls.clear()
                with patch.object(e,'call_utility_all_async',pending):
                    reply=await c.command('clean',dict(expected=c.current))
                    calls=list(e.calls)
                    self.assertEqual(reply['code'],'RESTART_REQUIRED',reply)
                    self.assertTrue(reply['restart_required'] and reply['recovery_required'])
                    self.assertFalse(reply['recovery_proven'] or reply['traffic_released'])
                    self.assertEqual([w['rank'] for w in reply['evidence']['applied']],[0,1])
                    self.assertEqual(reply['operation'],dp.read_record(root/'hold')['operation'])
                    self.assertTrue(e.paused and e.gate.quarantined and not (root/'open').exists())
                    self.assertNotIn('resume_scheduler',calls)
                    self.assertEqual(await c.command('status',{}),reply)
                    self.assertEqual(await c.command('clean',dict(expected=c.current)),reply)
                    self.assertEqual(e.calls,calls)

    async def test_both_pending_orders_are_accounted_before_isolation(self):
        for restart in (0,1):
            with self.subTest(restart=restart),tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                e=Engines(root,None)
                e.front['api_count']=1
                e.pair.census.update(apis=[0],api_count=1)
                del e.pair.census['api_roster'][1]
                c=dp.PairedControl(e.gate,e.pair.census)
                call=e.call_utility_all_async
                async def mixed(method,*args):
                    rows=await call(method,*args)
                    if method=='collective_rpc' and args[2][0]=='applied':
                        rows[restart][0].update(restart_required=True,ok=False)
                        rows[1-restart][0].update(partial_write=True,ok=False)
                    return rows
                with patch.object(dp,'lease',locked),patch.object(dp,'frontend',return_value=e.front), \
                     patch.object(e,'call_utility_all_async',mixed):
                    ev=dict(site=e.pair.site,discovery={str(r):dict(witness='w') for r in (0,1)},permit='x')
                    reply=await c.switch(e.pair.ctx,PATCH_CAST,ev,0)
                self.assertEqual(reply['code'],'RESTART_REQUIRED')
                self.assertFalse(reply['stop_proven'] or reply['recovery_proven'] or reply['traffic_released'])
                proof=reply['evidence']['recovery_hold']
                self.assertEqual(proof['verified_members'],[0,1])
                self.assertEqual(proof['operation'],dp.read_record(root/'hold')['operation'])
                self.assertEqual([r['engine'] for r in proof['affected'] if r['partial']],[1-restart])
                self.assertEqual([r['rank'] for r in proof['affected'] if r['restart']],[restart])
                self.assertEqual(e.calls.count('applied'),1)
                self.assertFalse(set(e.calls).intersection(('resume_scheduler','rolled_back','verify')))
                self.assertTrue(e.gate.quarantined and e.paused and not (root/'open').exists())

    def test_recovery_roster_order_and_missing_or_stale_member(self):
        for width in (1,2,8):
            groups=[list(range(2*width-1,-1,-2)),list(range(2*width-2,-1,-2))]
            ranks=groups[0]+groups[1]
            boots={str(r):'boot'+str(r) for r in ranks}
            reports=[dict(rank=r,engine=i,boot=boots[str(r)]) for i,g in enumerate(groups) for r in g]
            ev=dict(operation='current')
            dp.check_recovery_group(reports,groups,boots,'applied',ev)
            for bad in (reports[:-1],reports[::-1],reports+[reports[-1]],
                        reports[:-1]+[dict(reports[-1],boot='stale')]):
                with self.assertRaisesRegex(ValueError,'RECOVERY_MEMBER'):
                    dp.check_recovery_group(bad,groups,boots,'applied',ev)
                self.assertNotIn('recovery_hold',ev)
            reports[-1]['partial_write']=1
            with self.assertRaisesRegex(ValueError,'RECOVERY_UNRESOLVED'):
                dp.check_recovery_group(reports,groups,boots,'applied',ev)
            terminal,=ev['recovery_hold']['affected']
            self.assertEqual(terminal['invalid'],['partial_write'])
            self.assertEqual(terminal['rank'],ranks[-1])

    async def test_stale_marker_keeps_native_scheduler_paused(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            e=Engines(root,None)
            c=dp.PairedControl(e.gate,e.pair.census)
            base=e.call_utility_all_async
            async def rotated(method,*args):
                rows=await base(method,*args)
                if method=='collective_rpc' and args[2][0]=='verify':
                    save(root/'hold',dict(dp.read_record(root/'hold'),operation='another'))
                return rows
            with patch.object(dp,'lease',locked),patch.object(dp,'frontend',return_value=e.front), \
                    patch.object(e,'call_utility_all_async',rotated):
                ev=dict(site=e.pair.site,discovery={str(r):dict(witness='w') for r in (0,1)},permit='x')
                reply=await c.switch(e.pair.ctx,PATCH_CAST,ev,0)
            self.assertIn('RELEASE_OWNER',reply['code'])
            self.assertTrue(e.paused and e.gate.quarantined)
            self.assertFalse((root/'open').exists())
            self.assertNotIn('resume_scheduler',e.calls)

    async def test_terminal_decision_cannot_recreate_open(self):
        for reply in [dict(exit_code=5,outcome='restart_required',recovery_required=True),
                      dict(exit_code=0,outcome='applied',restart_required=True),
                      dict(exit_code=0,outcome='applied',recovery_proven=True),
                      dict(exit_code=4,outcome='rolled_back',recovery_proven=False)]:
            with self.subTest(reply=reply), tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                e=Engines(root,None)
                c=dp.PairedControl(e.gate,e.pair.census)
                save(root/'hold',dict(operation='same'))
                with patch.object(dp,'lease',locked), patch.object(c,'_transition',AsyncMock(return_value=reply)):
                    out=await c.switch(e.pair.ctx,PATCH_CAST,dict(operation='same'),0)
                self.assertTrue(e.gate.quarantined and out.get('recovery_required'))
                self.assertEqual(out['exit_code'],5)
                self.assertFalse((root/'open').exists())
                self.assertTrue((root/'hold').exists())

    async def test_one_worker_pending_keeps_scheduler_and_traffic_closed(self):
        for phase in ('applied','verify'):
            for reason in ('restart_required','recovery_required','partial_write'):
                with self.subTest(phase=phase,reason=reason), tempfile.TemporaryDirectory() as folder:
                    root=Path(folder)
                    e=Engines(root,None)
                    e.front['api_count']=1
                    e.pair.census.update(apis=[0],api_count=1)
                    del e.pair.census['api_roster'][1]
                    c=dp.PairedControl(e.gate,e.pair.census)
                    base=e.call_utility_all_async
                    async def pending(method,*args):
                        rows=await base(method,*args)
                        if method=='collective_rpc' and args[2][0]==phase:
                            rows[1][0][reason]=True
                        return rows
                    with patch.object(dp,'lease',locked),patch.object(dp,'frontend',return_value=e.front), \
                            patch.object(e,'call_utility_all_async',pending):
                        evidence=dict(site=e.pair.site,discovery={str(r):dict(witness='w') for r in (0,1)},permit='x')
                        reply=await c.switch(e.pair.ctx,PATCH_CAST,evidence,0)
                    self.assertTrue(reply.get('recovery_required'))
                    self.assertFalse(reply.get('recovery_proven'))
                    self.assertEqual(reply['exit_code'],5)
                    self.assertTrue(e.paused and e.gate.quarantined)
                    self.assertNotIn('resume_scheduler',e.calls)
                    self.assertFalse((root/'open').exists())
                    self.assertTrue((root/'hold').exists())
                    self.assertTrue(evidence[phase][1][reason])

    async def test_one_api_still_requires_two_engines(self):
        for err in (None,'missing','applied','foreign','late_max'):
            with self.subTest(error=err), tempfile.TemporaryDirectory() as folder:
                e,c,r=await self.attempt(Path(folder),err,1)
                self.assertEqual(r['exit_code'],0 if err is None else 4 if err=='applied' else 5)
                self.assertEqual(e.gate.quarantined,err in ('foreign','late_max','missing'))
                if err is None:
                    self.assertTrue(r['recovery_proven'])
                    self.assertEqual(len(r['ranks']),2)
                    self.assertEqual(e.calls.count('pause_generation'),2)
                    self.assertEqual(e.calls.count('resume_scheduler'),2)

    def test_invalid_api_roster(self):
        from copy import deepcopy
        with tempfile.TemporaryDirectory() as folder:
            e=Engines(Path(folder),None)
            for change in ({'api_count':1},{'apis':[0,0]}, {'apis':[0]},
                           {'api_roster':{0:{}}}, {'api_roster':dict.fromkeys([0,1],dict(pid=1,boot='s'))}):
                with self.subTest(change=change),self.assertRaises(ValueError):
                    dp.PairedControl(e.gate,dict(deepcopy(e.pair.census),**change))
            p=Path(folder)
            (p/'start-0').touch()
            dp.check_registrations(p,[0])
            with self.assertRaisesRegex(ValueError,'API_REGISTRATION_DRIFT'):
                dp.check_registrations(p,[0,1])
            (p/'start-1').touch()
            dp.check_registrations(p,[0,1])
            with self.assertRaisesRegex(ValueError,'API_REGISTRATION_DRIFT'):
                dp.check_registrations(p,[0])

    async def test_clean_and_rollback(self):
        for err in (None,'drained','applied'):
            with self.subTest(err=err), tempfile.TemporaryDirectory() as path:
                e,c,r=await self.attempt(Path(path),err)
                self.assertEqual(r['exit_code'],4 if err else 0,r)
                self.assertTrue(r['recovery_proven'])
                self.assertIsNone(c.current)
                self.assertFalse(e.gate.quarantined)
                self.assertEqual(e.calls.count('resume_scheduler'),1 if err else 2)
                self.assertEqual(e.calls.count('reset_encoder_cache'),{None:2,'drained':0,'applied':1}[err])
                self.assertTrue(all(b.audit()['bytes_verified'] for b in e.pair.modules.values()))

    async def test_wait_for_peer_without_double_submit(self):
        with tempfile.TemporaryDirectory() as path:
            e,c,r=await self.attempt(Path(path),'finishing')
            self.assertEqual(r['exit_code'],0,r)
            self.assertEqual(e.calls[:9],['is_scheduler_paused','is_running','has_work']*3)
            self.assertEqual(e.calls.count('pause_generation'),1)
            self.assertEqual(e.calls.count('resume_scheduler'),1)
            self.assertTrue(all(b.matches() for b in e.pair.modules.values()))
            self.assertFalse(e.gate.quarantined)

    async def test_uncertain_or_stuck_before_pause(self):
        for err in ('busy','unknown_busy'):
            with tempfile.TemporaryDirectory() as path, patch.object(asyncio,'sleep',new=AsyncMock()):
                e,c,r=await self.attempt(Path(path),err)
                self.assertEqual(r['exit_code'],5)
                self.assertTrue(e.gate.quarantined)
                self.assertFalse(set(e.calls)&{'pause_generation','resume_scheduler','applied'})
                self.assertEqual(e.calls.count('has_work'),64 if err=='busy' else 1)

    async def test_isolate(self):
        for err in ('foreign','missing','cache','prefix','late_max','late_reader'):
            with self.subTest(err=err), tempfile.TemporaryDirectory() as path:
                e,c,r=await self.attempt(Path(path),err)
                self.assertEqual(r['exit_code'],5)
                self.assertTrue(e.gate.quarantined)
                self.assertFalse((Path(path)/'open').exists())
                self.assertEqual(e.calls.count('pause_generation'),int(err!='foreign'))
                self.assertEqual(e.calls.count('resume_scheduler'),int(err in ('late_max','late_reader')))
                if err in ('late_max','late_reader'):
                    self.assertFalse(e.paused)
                count=len(e.calls)
                self.assertIs(await c.command('clean',{}),c.failure)
                self.assertEqual(len(e.calls),count)
