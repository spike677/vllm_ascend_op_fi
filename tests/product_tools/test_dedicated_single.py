"""Single-engine TP2 checks for the same two-Worker visual lifecycle."""
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import torch

from dcatpfi_tools import service_dedicated as dp
from dcatpfi_tools.service_dedicated_single import SingleDiscovery
from dcatpfi_tools.service_transition_evidence import Transition
from fault_injection.b3.service_visual import V41Visual
from fault_injection.b3.service_worker import Binding
from fault_injection.b3.service_catalogue import PATCH, PATCH_CAST
from test_visual_binding import Root
from test_dedicated_dp import locked, Engines


def cache():
    return dict(caches=dict(encoder_cache=0, tmp_encoder_cache=0, cpu_encoder_cache=0,
                            cached=0, _pending_encoder_cache_copies=0))


class FakeTransport(Engines):
    """Use a single native return containing both real CPU bindings."""
    def __init__(self,path,error):
        super().__init__(path,error)
        self.front={'engines':(0,), 'api_count':1}
        self.identity=[dict(rank=i,capacity=1,runtime=dict(dp=1,model_role='index_query',runner='v1'),
                            boot=self.boots[str(i)]) for i in self.members]
        self.pair.site='vision.patch_embed.proj'
        base=Root(True).eval()
        for r in self.members:
            model=Root(True).eval()
            model.load_state_dict(base.state_dict())
            obj=Binding(NS(model=model),model.vision.patch_embed.proj,V41Visual,None,role=PATCH)
            obj.site=self.pair.site
            self.pair.modules[r]=obj

    async def rpc(self,stage,**kw):
        rows=await super().rpc(stage,**kw)
        for r in rows:
            r['encoder']=cache()
        return rows

    async def call_utility_all_async(self,method,*args):
        if method=='pause_scheduler':
            method='pause_generation'
        elif method in ('pause_generation','reset_prefix_cache'):
            raise AssertionError(method)
        replies=await super().call_utility_all_async(method,*args)
        if method!='collective_rpc':
            return replies[:1]
        rows=[]
        for (row,) in replies:
            row.update(engine=0,encoder=cache())
            if row['stage']=='verify' and row['rank']==1 and self.error=='pending':
                row['encoder']['caches']['_pending_encoder_cache_copies']=1
            rows.append(row)
        return [rows]


class DedicatedSingleTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_bindings(self):
        for error in (None,'applied','missing','pending'):
            with self.subTest(error=error),tempfile.TemporaryDirectory() as folder:
                f=FakeTransport(Path(folder),error)
                d=object.__new__(SingleDiscovery)
                d.__dict__.update(vars(f))
                d.rpc=f.rpc
                f.gate.local=d
                cx=f.pair.ctx
                ctx=Transition(cx.service,cx.generation,cx.owner,(0,1),False,True,False,'enable')
                census=dict(run=ctx.service,apis=[0],api_count=1,
                            api_roster={0:dict(pid=1,boot='b')},tp={0:[0,1]},ep=[0,1],
                            prefix=False,async_scheduling=False,profile='v41',width=2,development_only=True)
                c=dp.PairedControl(f.gate,census)
                ev=dict(site=f.pair.site,discovery={'0':dict(witness='x'),'1':dict(witness='y')},permit='p')
                with patch.object(dp,'lease',locked),patch.object(dp.single,'frontend',return_value=f.front):
                    c.generation=ctx.generation
                    reply=await c.switch(ctx,PATCH_CAST,ev,0)
                    if error is None:
                        self.assertEqual(reply['exit_code'],0,reply)
                        self.assertTrue(ev['prefix_disabled'])
                        for b in f.pair.modules.values():
                            with torch.inference_mode():
                                x=torch.arange(24).reshape(4,6).float()/13
                                b.runner.model._process_image_input([x],[(2,2)])
                            self.assertEqual(b.snapshot()['readers'],1)
                        reply=await c.command('clean',dict(expected=c.current))
                    if error in ('missing','pending'):
                        self.assertTrue(f.gate.quarantined)
                        self.assertNotIn('resume_scheduler',f.calls)
                    else:
                        self.assertEqual(reply['exit_code'],4 if error else 0,reply)
                        self.assertTrue(reply['recovery_proven'])
                        self.assertTrue(all(b.audit()['idle_audit'] for b in f.pair.modules.values()))
