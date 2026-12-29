"""Exercise the installed controller admission and transaction with two CPU engines.

No listener or device. Both deployments must be explicitly declared and
matched to a single-API startup census before processing any grant.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from dcatpfi_tools import service_dedicated as control
from dcatpfi_tools.service_discovery import snapshot
from dcatpfi_tools.service_replicas import ReplicaDiscovery, merge_views
from fault_injection.b3.service_admission import permit
from fault_injection.b3.service_catalogue import PATCH_CAST, PATCH_NAMES
from test_replica_switch import Pair, Q, V
from test_service_replicas import MockCore
from tools.service_validation.dedicated_review import switch as review_switch


@contextmanager
def in_process(folder, exclusive):
    # No POSIX lock inference on a Windows host.
    assert exclusive and folder.is_dir()
    yield True


class TwoEngines(MockCore):
    """The client returns engines 1, 0 and local replies in reverse TP order."""

    def __init__(self, groups, fault, *, release=None):
        super().__init__(len(groups[0]))
        self.args.api_server_count = 1
        self.pair = Pair(groups, release=release)
        self.names = (PATCH_CAST,) if release is None else PATCH_NAMES
        self.identity, self.sites = self.pair.identity, self.pair.sites
        self.groups = groups
        self.paused = False
        self.fault = fault
        self.last = groups[1][-1]
        self.barriers = 0

    def encoder(self):
        if self.groups == V:
            return dict(caches=dict(encoder_cache=0, tmp_encoder_cache=0, cpu_encoder_cache=0,
                                    cached=0, _pending_encoder_cache_copies=0))
        return dict(request_inputs=0, caches=dict(encoder_outputs=0))

    def worker(self, engine, local, stage, data):
        rank = self.groups[engine][local]
        x = self.identity[rank]
        row = dict(ok=True, stage=stage, boot=x['boot'], rank=rank, engine=engine, run=x['replica']['run'])
        if stage == 'identity':
            return dict(row, identity=x)
        assert data['boots'][str(rank)] == x['boot']
        if stage == 'resolve':
            return dict(row, sites={n:dict(self.sites[rank], candidate_only=True, reason='CPU')
                                    for n in self.names if n in data['names']})
        assert stage == 'status'
        b = self.pair.modules[rank]
        return dict(row, trace=None, binding=list(b.key) if b.key else None, encoder=self.encoder(),
                    synchronized=True, report=b.snapshot() if b.key else dict(idle=True,pins=0))

    def step(self, engine, rank, phase, data):
        b = self.pair.modules[rank]
        name = data['name']
        assert name in self.names
        witness = self.sites[rank]['witness']
        assert data['witnesses'][str(rank)] == witness
        row = dict(data['stamp'], stage=phase, operation=data['operation'], rank=rank, engine=engine,
                   name=name, site=b.site, boot=self.identity[rank]['boot'], ok=True,
                   encoder=self.encoder(), synchronized=True)
        if data['stamp']['action']=='enable' and phase in ('drained','applied'):
            grant = permit(name,witness,rank,self.groups[0]+self.groups[1],data['boots'])
            assert grant == data['permit']
            row.update(permit=grant, witness=witness)
        if rank == self.last and phase == self.fault:
            row.update(ok=False, refused=True, error='SECOND_DECLINED')
        elif phase in ('drained','applied','rolled_back'):
            row.update(b.step(phase,data['stamp'],name))
        elif phase == 'no_write':
            row.update(no_write_proven=True)
        elif b.key:
            row.update(binding_verified=b.matches())
        else:
            row.update(b.audit())
        if self.fault == 'audit' and rank == self.last and phase == 'verify' and not b.key:
            row['bytes_verified'] = False
        row['binding'] = list(b.key) if b.key else None
        return row

    async def call_utility_all_async(self, method, *args):
        if method == 'collective_rpc' and args[0] == 'dcat_service':
            return await super().call_utility_all_async(method,*args)
        if method == 'collective_rpc':
            assert args[0] == 'dcat_visual_step'
            phase,data = args[2]
            self.log.append(phase)
            result = [[self.step(e,r,phase,data) for r in reversed(self.groups[e])]
                      for e in self.engine_ranks_managed]
            if phase == 'applied' and self.fault == 'missing':
                result[0].pop()
            return result
        self.log.append(method)
        if method == 'is_scheduler_paused':
            return [self.paused]*2
        if method == 'is_running':
            return [True,True]
        if method == 'has_work':
            return [False,False]
        if method in ('pause_generation','pause_scheduler'):
            expected = 'pause_scheduler' if self.groups==V else 'pause_generation'
            assert method==expected and args==('wait',False) and not self.paused
            self.paused = True
        elif method == 'resume_scheduler':
            assert self.paused
            self.paused = False
            if self.fault == 'late':
                raise TimeoutError('CPU_LATE_MAX')
        elif method == 'reset_prefix_cache':
            assert self.paused and args==(False,False)
            return [self.fault != 'cache',True]
        else:
            assert method == 'reset_encoder_cache' and self.paused
        return [None,None]

    async def confirm(self,census,op):
        self.barriers += 1
        marker = dict(run=census['run'],operation=op,nonce=self.barriers)
        return {0:dict(api=0,run=census['run'],query=marker,failed=False,inflight=0,unfinished=0,
                       accepted=7,complete=7,**census['api_roster'][0])}

    def read(self):
        with torch.inference_mode():
            result = {}
            for r,b in self.pair.modules.items():
                image = b.runner.model._process_image_input
                if self.groups == V:
                    result[r] = image([torch.linspace(-2,2,24).reshape(4,6)],[[2,2]])[0]
                else:
                    result[r] = image(torch.linspace(-2,2,4*512).reshape(4,1,2,16,16),[[1,1,2],[1,1,2]])
            return result


async def issue(ctrl, action):
    if action=='enable':
        reply=await ctrl.command('enable', dict(owner='dcat-'+'d'*32, name=PATCH_CAST))
    else:
        reply=await ctrl.command('clean', dict(expected=ctrl.current))
    return json.loads(json.dumps(reply))


class RealMethods(unittest.IsolatedAsyncioTestCase):
    async def case(self,groups,fault=None):
        sim = TwoEngines(groups,fault)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        grant = root/'permit.json'
        with patch.dict(os.environ,DCAT_SERVICE_PROFILE=sim.pair.census['profile'],
                        DCAT_DISCOVERY_RUN_ID=sim.pair.census['run'],DCAT_DEDICATED_TASK='visual',DCAT_DEDICATED_DP='',
                        DCAT_SERVICE_TRIAL_FILE=str(grant)), patch.object(control,'lease',in_process), \
                patch('fault_injection.b3.service_worker.software',return_value={'sha256':'b'*64}):
            local = ReplicaDiscovery(sim,sim.args)
            await local.start()
            apis = json.loads(json.dumps([await snapshot(local,[PATCH_CAST],phase='startup')]))
            census = merge_views(apis)
            control.save(root/'open',dict(run=census['run']))
            gate = SimpleNamespace(root=root,local=local,index=0,confirm=sim.confirm,quarantined=False,inflight=0)
            gate.abort = lambda error:setattr(gate,'quarantined',True)
            with self.assertRaisesRegex(ValueError,'UNSUPPORTED_CONTROL_TOPOLOGY'):
                control.PairedControl(gate,census)
            right,wrong='isolated-q4-2x2','isolated-v41-2x8'
            if groups==V:
                right,wrong=wrong,right
            os.environ['DCAT_DEDICATED_DP']=wrong
            with self.assertRaisesRegex(ValueError,'PAIRED_CONTROLLER_LAYOUT'):
                control.PairedControl(gate,census)
            os.environ['DCAT_DEDICATED_DP']=right
            txn=control.PairedControl(gate,census)
            self.assertEqual(txn.groups,groups)
            missing=await issue(txn,'enable')
            self.assertEqual(missing['exit_code'],4)
            self.assertFalse(sim.paused)
            self.assertEqual(sim.barriers,0)
            targets_by_rank = {str(r):s['witness'] for r,s in sim.sites.items()}
            statement = dict(scope='isolated-development',boots=local.boots,
                             expires=int(time.time())+60,targets={PATCH_CAST:targets_by_rank})
            grant.write_text(json.dumps(statement),encoding='utf-8')
            grant.chmod(0o400)
            try:
                before = sim.read()
                opened = await issue(txn,'enable')
                if fault in ('drained','applied'):
                    self.assertEqual(opened.get('exit_code'),4,opened.get('code'))
                    self.assertEqual(opened['outcome'],'no_write' if fault=='drained' else 'rolled_back')
                    self.assertTrue(opened['recovery_proven'])
                    self.assertEqual(opened['evidence']['first_refusal']['rank'],sim.last)
                    self.assertFalse(gate.quarantined)
                    self.assertTrue(all(b.audit()['bytes_verified'] for b in sim.pair.modules.values()))
                    self.assertTrue(all(torch.equal(x,before[r]) for r,x in sim.read().items()))
                    return sim
                if fault in ('missing','late','cache'):
                    self.assertEqual(opened['exit_code'],5)
                    self.assertTrue(opened['recovery_required'] and gate.quarantined)
                    self.assertNotIn('recovery_proven',opened)
                    if fault=='missing':
                        missing=opened['evidence']['unverified_replies']
                        self.assertEqual(missing['stage'],'applied')
                        self.assertEqual(sum(map(len,missing['ranks_by_engine'])),sum(map(len,groups))-1)
                        self.assertEqual(opened['evidence']['applied'],[])
                    self.assertFalse((root/'open').exists())
                    return sim
                self.assertEqual(opened['exit_code'],0,opened.get('code'))
                key = opened['active_key']['key']
                statement['sha256'] = opened['evidence']['permit']
                self.assertEqual(review_switch(opened,key,apis,'enable',statement),[7])
                for _ in range(2):
                    self.assertTrue(all(not torch.equal(x,before[r]) for r,x in sim.read().items()))
                for b in sim.pair.modules.values():
                    self.assertEqual(b.snapshot()['attempts']['hits'],2)
                    self.assertGreaterEqual(b.snapshot()['readers'],2)
                grant.chmod(0o600)
                grant.unlink()  # an already pinned recovery must not require a fresh grant
                status=await txn.command('status',{})
                self.assertEqual(status['exit_code'],0,status.get('code'))
                self.assertEqual([r['rank'] for r in status['ranks']],list(txn.members))
                closed = await issue(txn,'disable')
                if fault=='audit':
                    self.assertTrue(gate.quarantined and closed['recovery_required'])
                    self.assertEqual(closed['exit_code'],5)
                    self.assertFalse((root/'open').exists())
                    return sim
                self.assertEqual(closed['exit_code'],0,closed.get('code'))
                self.assertEqual(review_switch(closed,key,apis,'disable',None),[7])
                self.assertTrue(closed['recovery_proven'])
                self.assertTrue(all(torch.equal(x,before[r]) for r,x in sim.read().items()))
                self.assertTrue(all(b.audit()['bytes_verified'] for b in sim.pair.modules.values()))
                self.assertFalse(opened['qualification_granted'] or closed['qualification_granted'])
                return sim
            finally:
                if grant.exists():
                    grant.chmod(0o600)

    async def test_readers_and_recovery(self):
        for groups in (Q,V):
            sim = await self.case(groups)
            self.assertEqual(sim.log.count('resume_scheduler'),2)
            self.assertEqual(sim.log.count('applied'),2)
            self.assertEqual(sim.log.count('reset_prefix_cache'),2)

    async def test_peer_refusal(self):
        for groups in (Q,V):
            for fault in ('drained','applied'):
                sim = await self.case(groups,fault)
                self.assertEqual(sim.log.count('applied'),int(fault=='applied'))
                self.assertEqual(sim.log.count('rolled_back'),int(fault=='applied'))
                self.assertEqual(sim.log.count('resume_scheduler'),1)

    async def test_partial_failure(self):
        for groups in (Q,V):
            for fault in ('missing','late','cache','audit'):
                sim = await self.case(groups,fault)
                self.assertEqual(sim.log.count('applied'),1+int(fault=='audit'))
                self.assertEqual(sim.log.count('resume_scheduler'),int(fault in ('late','audit')))
