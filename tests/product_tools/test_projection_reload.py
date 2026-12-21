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
        self.identity=[dict(rank=r,runtime=dict(runner='v2')) for r in self.members]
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
        assert name=='dcat_reload_evidence'
        phase,data=params
        if phase=='native':
            self.commands.append('reload_weights')
            assert timeout==220 and set(data)=={'operation','boots'} and kw is None
            if self.error=='timeout':
                raise TimeoutError()
            replies=[dict(rank=i,boot=self.boots[str(i)],run=self.service,operation=data['operation'],
                          result=None,prior='empty',synchronized=True,context_restored=True,
                          context=dict(name='set_current_vllm_config')) for i in self.members]
            if self.error=='stale':
                replies[1]['operation']='prior'
            if self.error=='ambient':
                replies[1]['context_restored']=False
            if self.error=='duplicate':
                replies[1]=replies[0]
            return [replies[:1] if self.error=='partial' else replies]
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
                      'timeout','resume','ambient','duplicate','stale'):
            with self.subTest(error=error):
                await self.exercise(error)

class ConfigScope(TestCase):
    def exercise(self,failure):
        import sys
        cfg=object()
        prior=cfg if failure=='owned' else object() if failure=='foreign' else None
        state=NS(calls=0,active=prior)
        @contextmanager
        def current(value):
            self.assertIs(value,cfg)
            state.active=cfg
            try:
                yield
            finally:
                if failure!='leak':
                    state.active=prior
        def reload():
            state.calls+=1
            self.assertIs(state.active,cfg)
            if failure=='native':
                raise RuntimeError('loader failed')
            if failure=='switch':
                state.active=object()
        worker=NS(_dcat_reload_stage=('prepared','op'),vllm_config=cfg,
                  model_runner=NS(vllm_config=object() if failure=='mismatch' else cfg),
                  reload_weights=reload)
        fake=NS(get_current_vllm_config_or_none=lambda:state.active,set_current_vllm_config=current)
        with patch.dict(sys.modules,{'vllm':NS(config=fake),'vllm.config':fake}):
            if failure in (None,'owned'):
                result=evidence.native_reload(worker,'op')
                self.assertTrue(result['context_restored'])
                self.assertIsNone(result['result'])
                self.assertEqual(worker._dcat_reload_stage,('returned','op'))
            else:
                with self.assertRaises((RuntimeError,ValueError)):
                    evidence.native_reload(worker,'op')
            if failure!='leak':
                self.assertIs(state.active,prior)
            if failure not in ('foreign','mismatch'):
                with self.assertRaisesRegex(ValueError,'NOT_PREPARED'):
                    evidence.native_reload(worker,'op')
                self.assertEqual(state.calls,1)
            else:
                self.assertEqual(state.calls,0)

    def test_restore_without_replay(self):
        for failure in (None,'owned','foreign','mismatch','leak','native','switch'):
            with self.subTest(failure=failure):
                self.exercise(failure)

    def test_packed_extent_is_checked_against_owning_bytes(self):
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import checked_extent
        for n in (256*2048*64,256*2048*32):
            raw=dict(element_size=4,count=n,backing=n*4)
            with self.assertRaisesRegex(ValueError,'STORAGE_BOUND'):
                checked_extent(units=4*n,**raw)
            for units in (n,4*n):
                self.assertEqual(checked_extent(units=units,packed_nz_int32=True,**raw),4*n)
            for bad in (dict(units=n-1),dict(units=8*n),dict(backing=4*n-1),
                        dict(backing=4*n+1),dict(element_size=2)):
                with self.assertRaisesRegex(ValueError,'PACKED_EXTENT'):
                    checked_extent(**(dict(raw,units=4*n,packed_nz_int32=True)|bad))
        self.assertEqual(checked_extent(units=64,element_size=2,count=57,backing=128),128)
