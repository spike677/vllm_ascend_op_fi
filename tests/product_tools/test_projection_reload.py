"""Exercise the installed maintenance control with simulated vLLM replies."""
import asyncio
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from dcatpfi_tools import service_reload_control as ctrl
from dcatpfi_tools.service_dedicated import PairedControl
from dcatpfi_tools.service_dedicated_gate import save
from fault_injection.b3 import service_reload_evidence as evidence
from fault_injection.b3.service_projection_binding import BoundInventory
from test_projection_manifest import model_fixture


class Snapshot(TestCase):
    def test_slot_content_with_rebinding_and_derived_change(self):
        runner,ident,digest,spec=model_fixture('q4',True)
        def sample(generation):
            cache=BoundInventory(runner,ident,generation,digest,spec)
            x=evidence.snapshot(cache,runner,ident,generation)
            cache.invalidate()
            self.assertFalse(cache.pins)
            return x
        first=sample(0)
        self.assertFalse(first['missing'] or first['rejected'])
        self.assertEqual(sum('alias' in x for x in first['entries'].values()),30)
        a=runner.model.language_model.model.layers[3].self_attn.qkv_proj
        a.weight=a.weight.clone()
        second=sample(1)
        self.assertNotEqual(first['binding'],second['binding'])
        self.assertEqual(first['entries'],second['entries'])
        a.weight_scale_fp32[0]=200
        third=sample(2)
        self.assertEqual([k for k in second['entries'] if second['entries'][k]!=third['entries'][k]],
                         ['3.qkv.weight_scale_fp32'])


@contextmanager
def local(root,exclusive):
    assert exclusive
    yield True


class MockEngine:
    def __init__(self,root,failure=None):
        self.service='launch'
        self.members=(0,1)
        self.groups=(self.members,)
        self.boots={'0':'a','1':'b'}
        self.lock=asyncio.Lock()
        self.single=self.prefix=True
        self.v41=False
        self.current=None
        self.census={}
        self.error=failure
        self.commands=[]
        self.paused=failure=='existing'
        self.gate=NS(root=root,quarantined=False,abort=self.abort,confirm=self.confirm)
        self.d=NS(client=self,front='same',args=None,engine=NS(engine_core=self))
        save(root/'open',dict(run=self.service,generation=0))

    def abort(self,exc):
        self.gate.quarantined=True
        save(self.gate.root/'isolated',dict(reason=str(exc)))

    cache_ready=PairedControl.cache_ready

    async def confirm(self,census,op):
        return {0:dict(accepted=1)}

    def encoder(self):
        return dict(request_inputs=0,caches=dict(encoder_outputs=int(
            self.error=='reader' and 'reload_weights' in self.commands)))

    async def rpc(self,stage):
        assert stage=='status'
        return [dict(rank=r,boot=self.boots[str(r)],binding=None,trace=None,report=dict(idle=True,pins=0),
                     synchronized=True,encoder=self.encoder()) for r in self.members]

    async def call_utility_all_async(self,method,*args):
        self.commands.append(method)
        if method=='is_scheduler_paused':
            return [self.paused]
        if method=='is_running':
            return [True]
        if method=='has_work':
            return [False]
        if method=='pause_generation':
            assert args==('wait',False)
            self.paused=True
            return [None]
        if method=='reset_prefix_cache':
            return [self.error!='prefix']
        if method=='reset_encoder_cache':
            return [None]
        if method=='resume_scheduler':
            self.paused=False
            if self.error=='resume':
                raise TimeoutError()
            return [None]
        assert method=='collective_rpc' and self.paused
        name,timeout,params,kw=args
        self.commands.append(name)
        if name=='reload_weights':
            assert params==() and kw is None
            if self.error=='timeout':
                raise TimeoutError()
            return [[None] if self.error=='partial' else [None,None]]
        assert name=='dcat_reload_evidence'
        phase,data=params
        rows=[]
        for r in self.members:
            bad=r==1 and phase=='after'
            entries={'q':r+int(bad and self.error=='bytes')}
            slots=dict(declared=3,referenced=3,entries=entries,entries_sha256=ctrl.fingerprint(entries),
                       missing={},rejected={},methods={},manifest='x',selection='y',modules=3,read_bytes=128,
                       binding='before' if self.error=='generation' else phase)
            if self.error=='missing':
                slots['missing']={'w':'storage'}
            rows.append(dict(phase=phase,operation=data['operation'],run=self.service,synchronized=True,
                         rank=r,boot='old' if bad and self.error=='boot' else self.boots[str(r)],slots=slots,
                         encoder=self.encoder(),writes_by_tester=0,qualification_granted=False,source={}))
        return [rows[:1] if self.error=='rank' else rows]


class Control(IsolatedAsyncioTestCase):
    async def exercise(self,failure):
        with TemporaryDirectory() as d,patch.object(ctrl,'frontend',return_value='same'),patch.object(ctrl,'lease',local):
            root=Path(d)
            test=MockEngine(root,failure)
            self.assertEqual((await ctrl.command(test,'enable',{}))['exit_code'],4)
            self.assertEqual((await ctrl.command(test,'reference-reload',dict(run='wrong')))['exit_code'],4)
            self.assertFalse(test.commands)
            result=await ctrl.command(test,'reference-reload',dict(run='launch'))
            n=test.commands.count('reload_weights')
            self.assertEqual(n,0 if failure in ('existing','rank','missing') else 1)
            if failure:
                self.assertTrue(result['recovery_required'])
                self.assertTrue(test.gate.quarantined and (root/'isolated').exists())
                self.assertFalse((root/'open').exists())
                self.assertEqual(test.commands.count('resume_scheduler'),int(failure=='resume'))
            else:
                self.assertEqual(result['exit_code'],0)
                self.assertFalse(result['qualification_granted'])
                self.assertTrue((root/'open').exists() and not (root/'hold').exists())
                self.assertEqual(test.commands.count('resume_scheduler'),1)
            again=await ctrl.command(test,'reference-reload',dict(run='launch'))
            self.assertNotEqual(again['exit_code'],0)
            self.assertEqual(test.commands.count('reload_weights'),n)

    async def test_bound_once(self):
        await self.exercise(None)

    async def test_refuse_and_isolate(self):
        for error in ('existing','partial','bytes','rank','boot','generation','missing','prefix','reader',
                      'timeout','resume'):
            with self.subTest(error=error):
                await self.exercise(error)
