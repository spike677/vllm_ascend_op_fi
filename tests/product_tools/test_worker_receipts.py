"""Actual discovery and receipt validators, with CPU engine responses and no write permission."""
from copy import deepcopy
import json
import os
import unittest
from unittest.mock import patch

from dcatpfi_tools.service_dedicated import worker_rows
from dcatpfi_tools.service_discovery import snapshot
from dcatpfi_tools.service_replicas import ReplicaDiscovery, merge_views
from tools.service_validation.dedicated_review import switch
from test_service_replicas import MockCore


async def startup(width, prefix=True):
    core = MockCore(width)
    with patch.dict(os.environ, DCAT_SERVICE_PROFILE='q4' if width==2 else 'v41',
                    DCAT_DISCOVERY_RUN_ID='d'*32), \
            patch('fault_injection.b3.service_worker.software', return_value={'sha256':'digest'}):
        client = ReplicaDiscovery(core, core.args)
        await client.start()
        api = await snapshot(client,['projection'],phase='startup')
        for x in api['identity']:
            x['prefix'] = prefix
        return json.loads(json.dumps([api]))


def make_record(apis, *, enable, budget=False):
    api, = apis
    front = api['frontend']
    v41 = front['profile']=='v41'
    prefix = api['identity'][0]['prefix']
    run = front['run']
    key = [run, 'test-owner', 3, 'projection']
    action = 'enable' if enable else 'disable'
    op = 'operation-' + action
    stamp = dict(service=run, owner=key[1], generation=key[2], action=action)
    ev = dict(name=key[3], stamp=stamp, site='site', operation=op, started_inflight=0,
              profile='exclusive-'+front['profile'], engines=front['engines'], prepared_workers=[])
    stages = ['drained','applied','verify']
    if budget:
        ev.update(allocation_budget={},remaining_budget={})
        stages = ['budget','drained','reserved','applied','verify']
    if not prefix:
        ev['prefix_disabled'] = True
    for stage in stages:
        ev[stage] = []
    permit = dict(boots={},sha256='permit',targets={key[3]:{}})
    for x in api['identity']:
        rank = x['rank']
        permit['boots'][str(rank)] = x['boot']
        permit['targets'][key[3]][str(rank)] = 'target-%s'%rank
        worker = dict(ok=True,engine=x['replica']['engine'],rank=rank,boot=x['boot'],synchronized=True)
        encoder = (dict(caches=dict(encoder_cache=0,tmp_encoder_cache=0,cpu_encoder_cache=0,cached=0,
                                    _pending_encoder_cache_copies=0))
                   if v41 else dict(caches={'encoder_outputs':0},request_inputs=0))
        ev['prepared_workers'].append(dict(worker,stage='status',run=run,encoder=deepcopy(encoder),
                                           binding=None if enable else key))
        for stage in stages:
            ready = stage in ('budget','drained','reserved')
            row = dict(worker, **stamp, stage=stage, name=key[3], site='site', operation=op,
                       encoder=deepcopy(encoder), binding=key if enable!=ready else None)
            if enable and stage!='verify':
                row.update(permit='permit',witness='target-%s'%rank)
            if ready:
                row['ready'] = True
            elif enable:
                row['binding_verified'] = True
            else:
                row.update(restored=True,bytes_verified=True,idle_audit=True,hooks=0,owners=0,
                           leases=0,bindings=0)
            ev[stage].append(row)
    for phase in ('before','drained_apis','release_apis','after'):
        marker = dict(operation=op,run=run,nonce=phase)
        ev[phase] = {'0':dict(api=0,query=marker,run=run,pid=api['api_pid'],boot=api['api_boot'],
                              failed=False,inflight=0,unfinished=0,accepted=7,complete=7)}
    state = [('is_scheduler_paused',False),('is_running',True),('has_work',False)]
    held = [('is_scheduler_paused',True),*state[1:]]
    pause = 'pause_scheduler' if v41 else 'pause_generation'
    methods = [*state,(pause,None),*held]+[('collective_rpc',None)]*(len(stages)-1)
    if prefix:
        methods.append(('reset_prefix_cache',True))
    methods.extend([('reset_encoder_cache',None),('collective_rpc',None),*held,('resume_scheduler',None),*state])
    ev['calls'] = [dict(method=m,start=i,end=i+1,results=[v,v]) for i,(m,v) in enumerate(methods)]
    record = dict(outcome='applied',exit_code=0,recovery_proven=not enable,qualification_granted=False,
                  evidence=ev,ranks=deepcopy(ev['verify']))
    return record,key,apis,action,permit


class WorkerReceipts(unittest.IsolatedAsyncioTestCase):
    async def test_actual_engine_order_and_refusal(self):
        for width in (2,8):
            api, = await startup(width)
            census = merge_views([api])
            boots = {str(r):b for r,b in census['boots'].items()}
            groups = tuple(tuple(census['tp'][i]) for i in (0,1))
            engines = tuple(api['frontend']['engines'])
            self.assertEqual(engines,(1,0))
            responses = [[dict(rank=r,boot=boots[str(r)],engine=e,ok=True) for r in reversed(groups[e])]
                         for e in engines]
            responses[0][0]['ok'] = False
            rows = list(worker_rows(responses,groups,engines,boots))
            self.assertEqual([(e,r) for e,r,_ in rows],[(e,r) for e in (0,1) for r in groups[e]])
            self.assertEqual([r for e,r,row in rows if not row['ok']],[groups[1][-1]])
            for corrupt in ('missing','duplicate','wrong_group','old_boot','rank_bool','engine_bool','group_order'):
                bad = deepcopy(responses)
                if corrupt=='missing':
                    bad[0].pop()
                elif corrupt=='duplicate':
                    bad[0][0]=bad[0][1]
                elif corrupt=='wrong_group':
                    bad[0][0]=dict(bad[1][0],engine=1)
                elif corrupt=='old_boot':
                    bad[0][0]['boot']='old'
                elif corrupt=='rank_bool':
                    bad[0][0]['rank']=True
                elif corrupt=='engine_bool':
                    bad[0][0]['engine']=True
                else:
                    bad.reverse()
                with self.subTest(width=width,error=corrupt),self.assertRaises(ValueError):
                    next(worker_rows(bad,groups,engines,boots))

    async def test_capture_and_replay(self):
        for width in (2,8):
            for prefix in (False,True):
                apis = await startup(width,prefix)
                for enabled,budget in ((True,False),(True,True),(False,False)):
                    args = make_record(apis,enable=enabled,budget=budget)
                    self.assertEqual(switch(*args),[7])
                    self.assertFalse(args[0]['qualification_granted'])

    async def test_incomplete_or_stale(self):
        for width in (2,8):
            apis = await startup(width)
            for phase,change in (
                    ('prepared_workers',dict(engine=0)),('prepared_workers',dict(run='foreign')),
                    ('prepared_workers',dict(boot='old')),('prepared_workers',dict(ok=False)),
                    ('budget',dict(generation=2)),('drained',dict(operation='older')),
                    ('reserved',dict(ready=False)),('applied',dict(witness='target-1')),
                    ('verify',dict(binding_verified=False)),('verify',dict(synchronized=False))):
                args = make_record(apis,enable=True,budget=True)
                args[0]['evidence'][phase][-1].update(change)
                with self.subTest(phase=phase,change=change),self.assertRaises((RuntimeError,ValueError)):
                    switch(*args)
            for change in ('dropped','duplicate','foreign_service','foreign_boot','mixed_column','prefix',
                           'partial_cache','partial_resume','unclean','drift','wrong_order','profile'):
                args = make_record(deepcopy(apis),enable=False)
                ev = args[0]['evidence']
                if change=='dropped':
                    ev['applied'].pop()
                elif change=='duplicate':
                    ev['applied'][-1]=ev['applied'][-2]
                elif change=='foreign_service':
                    args[1][0]='foreign'
                elif change=='foreign_boot':
                    ev['applied'][-1]['boot']='other'
                elif change=='mixed_column':
                    args[2][0]['identity'][-1]['replica']['dp'].reverse()
                elif change=='prefix':
                    ev['prefix_disabled']=True
                elif change in ('partial_cache','partial_resume'):
                    method='reset_prefix_cache' if change=='partial_cache' else 'resume_scheduler'
                    next(c for c in ev['calls'] if c['method']==method)['results'].pop()
                elif change=='unclean':
                    ev['verify'][-1]['bytes_verified']=False
                elif change=='drift':
                    ev['verify'][-1]['owners']=1
                elif change=='wrong_order':
                    ev['applied'].reverse()
                else:
                    ev['profile']='exclusive-q4' if width==8 else 'exclusive-v41'
                with self.subTest(width=width,change=change),self.assertRaises((RuntimeError,ValueError)):
                    switch(*args)

    async def test_startup_and_permit_strictness(self):
        apis = await startup(2)
        for case in ('stale','missing','extra','engine_bool','idle_bool','boot','old_grant','final_dirty'):
            args = make_record(deepcopy(apis),enable=True)
            api = args[2][0]
            grant = args[-1]
            rank = str(api['members'][-1])
            if case=='stale':
                grant['boots'][rank]='old'
            elif case=='missing':
                del grant['targets']['projection'][rank]
            elif case=='extra':
                grant['targets']['projection']['1']='other'
            elif case=='engine_bool':
                api['status'][-1]['engine']=True
            elif case=='idle_bool':
                api['status'][-1]['report']['pins']=False
            elif case=='boot':
                api['identity'][-1]['boot']=api['identity'][0]['boot']
            elif case=='old_grant':
                args[0]['evidence']['applied'][-1]['permit']='expired'
            else:
                args[0]['ranks'][-1]['engine']=True
            with self.subTest(case=case), self.assertRaises((ValueError,RuntimeError)):
                switch(*args)
