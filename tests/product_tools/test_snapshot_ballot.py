"""Capacity barriers over a real controller, Worker transition and V1 bindings.

Only the device, the private transport and the surrounding deployment are
fixtures. Do not run a second RPC to repair a missing vote.
"""
import asyncio
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch
from dcatpfi_tools import service_dedicated as ctrl, service_dedicated_worker as worker
from dcatpfi_tools.service_transition_evidence import Transition
from dcatpfi_tools.service_dedicated_gate import save
from fault_injection.b3 import service_qsa_prebound as q, service_v41_prebound as v
from fault_injection.b3.service_projection import PersistentOperands
from fault_injection.b3.service_snapshot_ballot import verify_barriers
from fault_injection.b3.service_snapshot_budget import transient, fleet, workspace
from fault_injection.b3.service_worker import RECIPES
from test_v41_prebound import configured


def cache(*unused):
    return dict(caches=dict(encoder_cache=0,tmp_encoder_cache=0,cpu_encoder_cache=0,
                            cached=0,_pending_encoder_cache_copies=0))


class Transport(ctrl.single.SingleDiscovery):
    def __init__(self,folder,name,failure):
        self.front={'engines':(0,), 'api_count':1}
        self.client=self
        self.args=None
        self.engine=NS(engine_core=self)
        self.members=(0,1)
        self.name=name
        self.failure=failure
        self.stages=[]
        self.paused=False
        self.gate=NS(root=folder,index=0,local=self,confirm=self.confirm,abort=self.abort,
                     inflight=0,quarantined=False)
        save(folder/'open',dict(run='dedicated'))
        self.boots={}
        self.identity=[]
        self.workers=[]
        self.sites=[]
        self.snapshots=[]
        for rank in self.members:
            sim=configured(rank)
            inv=v.Inventory(sim.runner,sim.identity,sim.cache,sim.ops,names=q.PERSISTENT,links=sim.links)
            self.identity.append(dict(inv.identity,capacity=sim.runner.vllm_config.scheduler_config.max_num_seqs))
            self.boots[str(rank)]=inv.epoch
            self.sites.append(inv.targets[name].facts)
            self.workers.append(NS(_dcat_producers=inv,_dcat_service_identity=inv.identity,rank=rank,
                                   model_runner=inv.runner))
        self.physical=0
        self.allocation_calls=0
        self.writes=0

    async def confirm(self,*args):
        return {0:dict(accepted=1)}

    def abort(self,why):
        self.gate.quarantined=True

    async def rpc(self,stage,**kw):
        assert stage=='status'
        return [dict(encoder=cache(),synchronized=True,
                     binding=list(k) if (k:=getattr(getattr(w,'_dcat_binding',None),'key',None)) else None)
                for w in self.workers]

    def capacity(self,inv,device):
        extra=workspace(inv)
        available=dict(host=10**10,device=10**10)
        if self.stage=='budget' and self.failure=='total':
            available['host']=inv['resident_bytes']+2*extra['host']
        elif self.stage=='budget' and self.failure=='reader':
            available['host']=2*extra['host']-1
        elif self.stage=='reserved':
            available['host']=2*extra['host']-int(self.failure=='late')
            available['device']=extra['device']
        return dict(host='local-instance',device='npu:'+str(self.physical),inventory=inv,
                    available=available,temporary=extra)

    async def call_utility_all_async(self,method,*args):
        if method=='is_scheduler_paused':
            return [self.paused]
        if method=='is_running':
            return [True]
        if method=='has_work':
            return [False]
        if method=='pause_scheduler':
            assert args==('wait',False)
            self.paused=True
        if method=='resume_scheduler':
            self.paused=False
        if method!='collective_rpc':
            return [None]
        self.stage,data=args[2]
        self.stages.append(self.stage)
        out=[]
        for i,w in enumerate(self.workers):
            self.physical=i
            with patch.dict(sys.modules,{'torch_npu':w._dcat_producers.ops}):
                row=worker.DedicatedWorker.dcat_visual_step(w,self.stage,data)
            if self.stage=='budget' and i and self.failure in ('missing_copy','missing_peer','bad_width'):
                # A coherent size and count are insufficient. The same field
                # must be present in the read set, undo set and replica layout.
                row=deepcopy(row)
                proposal=row['demand']
                cap=proposal['capacity']
                inv=cap['inventory']
                fields=proposal['fields']
                key=next(k for k in fields if k.endswith('.weight_scale_fp32'))
                if self.failure=='bad_width':
                    fields[key]['bytes']-=4
                    inv['resident_bytes']-=4
                    inv['readback_bytes'][key]-=4
                else:
                    inv['resident_bytes']-=fields.pop(key)['bytes']
                    inv['logical']-=1
                    inv['allocations']-=1
                    if self.failure=='missing_peer':
                        del inv['readback_bytes'][key]
                cap['temporary']=workspace(inv)
            if self.stage=='budget' and i and self.failure=='clock':
                row['demand']['capacity']['at_ns']=1
            if self.stage=='budget' and i and self.failure=='stale':
                row['boot']='yesterday'
            if self.stage=='budget' and i and self.failure=='lost':
                continue
            out.append(row)
        return [out]


class SnapshotBallotTests(TestCase):
    def attempt(self,error,name=None):
        if name is None:
            name=q.PERSISTENT[0]
        with ExitStack() as st:
            root=Path(st.enter_context(tempfile.TemporaryDirectory()))
            st.enter_context(patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-v41-1x2',
                                        DCAT_DEDICATED_TASK='v41-snapshots'))
            f=Transport(root,name,error)
            pc=NS(**{k:lambda:None for k in ('get_tp_group','get_dp_group','get_ep_group','get_world_group')})
            st.enter_context(patch.dict(sys.modules,{'vllm.distributed.parallel_state':pc,'torch_npu':f.workers[0]._dcat_producers.ops}))
            st.enter_context(patch.object(torch,'npu',NS(synchronize=lambda:None),create=True))
            def group(w,*args):
                return dict(run='dedicated',engine=0,world=[0,1],rank=w.rank)
            def bind(obj,attr,value):
                st.enter_context(patch.object(obj,attr,value))
            bind(ctrl,'lease',lambda root,exclusive:nullcontext(exclusive))
            bind(ctrl.single,'worker_group',group)
            bind(ctrl.single,'frontend',lambda *a:f.front)
            bind(worker,'environment',lambda:root)
            bind(worker,'local_only',lambda *a:None)
            bind(worker,'worker',cache)
            bind(q,'permit',lambda *a:'granted')
            bind(q,'trial_checks',lambda *a:None)
            st.enter_context(patch('fault_injection.b3.service_projection_snapshots.sample',f.capacity))
            prepare=PersistentOperands.prepare
            install=PersistentOperands.install
            def copy(item):
                f.allocation_calls+=1
                prepare(item)
                if error=='partial' and f.physical==1 and f.allocation_calls==8:
                    raise MemoryError('test partial copy')
            def write(item):
                f.writes+=1
                install(item)
                if error=='write' and f.physical==1 and f.writes==8:
                    raise RuntimeError('second rank stopped after a write')
            bind(PersistentOperands,'prepare',copy)
            bind(PersistentOperands,'install',write)
            ctx=Transition('dedicated',1,'owner',(0,1),False,True,False,'enable')
            census=dict(run=ctx.service,apis=[0],api_count=1,api_roster={0:dict(pid=1,boot='b')},
                        tp={0:[0,1]},ep=[0,1],prefix=False,async_scheduling=False,profile='v41',
                        width=2,development_only=True)
            control=ctrl.PairedControl(f.gate,census)
            ev=dict(site=f.sites[0]['site'],discovery={str(i):x for i,x in enumerate(f.sites)},permit='granted')
            control.generation=ctx.generation
            reply=asyncio.run(control.switch(ctx,name,ev,0))
            if reply['exit_code']==0:
                release=asyncio.run(control.switch(Transition('dedicated',1,'owner',(0,1),False,True,False,'disable'),
                                                   name,dict(site=f.sites[0]['site']),0))
                self.assertEqual(release['exit_code'],0,str(release)[:380])
            return f,ev,reply

    def test_reject_before_copy(self):
        for error in ('total','clock','stale','lost'):
            with self.subTest(error=error):
                f,ev,reply=self.attempt(error)
                self.assertEqual((f.allocation_calls,f.writes),(0,0))
                self.assertEqual(f.stages[0],'budget')
                if error in ('lost','stale'):
                    self.assertEqual(reply['exit_code'],5)
                    self.assertTrue(f.gate.quarantined)
                else:
                    self.assertEqual(reply['outcome'],'no_write')
                    self.assertEqual(f.stages,['budget','no_write','verify'])
                    self.assertIn('QMM_SET_CAPACITY' if error=='total' else 'IDENTITY',ev['first_refusal']['error'])

    def test_disagreement_before_first_allocation(self):
        scale=next(n for n in q.PERSISTENT if RECIPES[n].mode=='weight_scale')
        for fault, reason in (('missing_copy','DERIVED_SET'),('missing_peer','LINEAR_LAYOUT'),
                              ('bad_width','DERIVED_BYTES')):
            with self.subTest(fault=fault):
                f,ev,reply=self.attempt(fault,scale)
                self.assertEqual(reply['outcome'],'no_write')
                self.assertEqual((f.allocation_calls,f.writes),(0,0))
                self.assertEqual(f.stages,['budget','no_write','verify'])
                self.assertIn('QMM_BARRIER_'+reason,ev['first_refusal']['error'])
                self.assertFalse(f.paused or f.gate.quarantined)
                self.assertTrue(all(r['idle_audit'] for r in ev['verify']))

    def test_partial_copy_and_late_shortage(self):
        for error,n in [('partial',8),('late',12)]:
            f,ev,reply=self.attempt(error)
            self.assertEqual(reply.get('outcome'),'no_write',str(reply)[:380])
            self.assertEqual((f.allocation_calls,f.writes),(n,0))
            self.assertFalse(f.paused or f.gate.quarantined)
            for w in f.workers:
                self.assertIsNone(w._dcat_binding._journal)
                self.assertIsNone(w._dcat_binding.key)
            self.assertNotIn('applied',f.stages)
            self.assertEqual([r['snapshot_bytes_held'] for r in ev['no_write']],[0,0])

    def test_postapproval_partial_write_rolls_back_all_members(self):
        for name in q.PERSISTENT:
            f,ev,reply=self.attempt('write',name)
            self.assertEqual(reply.get('outcome'),'rolled_back',str(reply)[:380])
            self.assertEqual((f.allocation_calls,f.writes),(12,8))
            self.assertFalse(f.paused or f.gate.quarantined)
            self.assertEqual(f.stages[-2:],['rolled_back','verify'])
            self.assertTrue(all(x['idle_audit'] and x['bytes_verified'] for x in ev['verify']))
            for w in f.workers:
                self.assertIsNone(w._dcat_binding._journal)
                self.assertIsNone(w._dcat_binding.key)

    def test_balanced_cost_and_exact_phases(self):
        for name in q.PERSISTENT:
            f,ev,reply=self.attempt(None,name)
            self.assertEqual(reply['exit_code'],0,str(reply)[:380])
            self.assertEqual(f.stages,['budget','drained','reserved','applied','verify','drained','applied','verify'])
            self.assertEqual((f.writes,f.allocation_calls),(12,12))
            verify_barriers(RECIPES[name].mode,f.sites,f.members,ev)
            for which in ('budget','reserved'):
                broken=deepcopy(ev)
                broken[which][1]['generation']+=1
                with self.assertRaises(ValueError):
                    verify_barriers(RECIPES[name].mode,f.sites,f.members,broken)

    def test_scale_trial_budgets_unchanged_weights_before_readback(self):
        scale=next(n for n in q.PERSISTENT if RECIPES[n].mode=='weight_scale')
        f,ev,reply=self.attempt('reader',scale)
        self.assertEqual((f.allocation_calls,f.writes),(0,0))
        self.assertEqual(reply['outcome'],'no_write')
        self.assertIn('QMM_SET_CAPACITY',ev['first_refusal']['error'])
        inv=dict(mode='weight_scale',largest_bytes=8192,
                 readback_bytes={'p.weight':32<<20,'p.weight_scale':8192})
        self.assertEqual(workspace(inv),dict(host=64<<20,device=12*8192))
        self.assertEqual(transient('weight',32<<20),dict(host=512<<20,device=0))

    def test_16_local_votes_cannot_reserve_a_shared_host(self):
        members=list(range(7,39,2))
        rows=[dict(rank=i,host='one',boot=str(i),operation='a',device=str(i),
                   available=dict(host=1536<<20,device=4096<<20),temporary=dict(host=0,device=0),
                   inventory=dict(mode='weight',storage='host',resident_bytes=128<<20,
                                  within_scope=True,gaps=[])) for i in members]
        self.assertTrue(all(fleet([r['rank']],[r])['capacity_checked'] for r in rows))
        self.assertEqual(fleet(members,rows)['gaps'][0]['excess'],512<<20)
        self.assertTrue(fleet(members,rows,resident_held=True)['capacity_checked'])

    def test_cannot_skip_budget_or_postcopy_barrier(self):
        for previous,phase in ((None,'drained'),(('id','drained'),'applied'),
                               (('other','reserved'),'applied'),(('id','reserved'),'reserved')):
            with self.assertRaises(ValueError):
                worker.transition(previous,phase,'id',True)
