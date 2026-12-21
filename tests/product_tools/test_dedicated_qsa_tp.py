"""Four CPU Workers exercising actual QSA journals under the paired controller.

The transport, source stack and device are substitutes. Startup binding, target
closure, permission, ordering, votes, calculation, readers and undo are real.
"""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import torch

from dcatpfi_tools import service_dedicated as controller, service_dedicated_worker as extension
from dcatpfi_tools.service_discovery import snapshot
from dcatpfi_tools.service_replicas import ReplicaDiscovery, merge_views
from fault_injection.b3 import service_qsa_replicas as projections
from fault_injection.b3.service_projection import PersistentOperands
from fault_injection.b3.service_snapshot_budget import workspace
from fault_injection.b3.service_snapshot_ownership import Owners
from tools.service_validation.replica_projection_review import persistent_cycle
from tools.service_validation.qsa_producer_review import cycle as review_cycle
from tools.service_validation.visual_cases import ep_shared_samples
from test_dedicated_wide import TwoEngines, in_process
from test_service_replicas import MockCore, group, parallel
import test_snapshot_ownership as ownership
import test_qsa_replicas as qsa


class Pair(TwoEngines):
    def __init__(self, rig, layers, fault, *, variable=False):
        MockCore.__init__(self,2)
        self.args.api_server_count=1
        self.groups=rig.owners.tp
        self.paused=False
        self.fault=fault
        self.barriers=0
        self.calls={'prepare':0,'install':0}
        self.delivered=0
        self.workers={}
        build=rig.rig.build

        def variable_batch(shard):
            # Set the fixture's batch API before the paired inventory pins it.
            fixture,local=build(shard)
            fixture.runner.prepare_inputs=FourWorkers.batch_inputs
            return fixture,local

        for i,rank in enumerate(rig.owners.members):
            with torch.random.fork_rng(devices=[]), ExitStack() as stack:
                if variable:
                    stack.enter_context(patch.object(rig.rig,'build',variable_batch))
                torch.manual_seed(13)
                _,inv=rig.make(rank,extension.scope(),weight_layers=layers,capacity=32,
                               requests=None if variable else [f'{i//2}-a',f'{i//2}-b'])
            env=inv.identity
            env.update(prefix=True,async_scheduling=True,capacity=32,eager=True)
            runner=inv.runner
            runner.reset_encoder_cache=lambda:None
            runner.encoder_cache=NS(encoder_outputs={},mm_features={})
            runner.vllm_config.parallel_config=parallel(2,i//2)
            self.workers[rank]=NS(model_runner=runner,rank=i%2,_dcat_service_identity=env,
                                  _dcat_producers=inv)
        self.last=self.groups[1][0]

    async def confirm(self,census,op):
        rows=await super().confirm(census,op)
        rows[0].update(accepted=self.delivered,complete=self.delivered)
        return rows

    def capacity(self,inv,device):
        extra=workspace(inv)
        free=10**10
        if self.fault=='host':
            # Every rank fits on its own, but their combined copies cannot fit.
            free=2*(inv['resident_bytes']+extra['host'])
        return dict(host='local-instance',device='npu:'+str(self.physical),
                    available=dict(host=free,device=10**10),inventory=inv,temporary=extra)

    def invoke(self,rank,stage,data,operation):
        w=self.workers[rank]
        replica=w._dcat_service_identity['replica']
        self.physical=rank
        assert w.rank==replica['worker_rank']
        classes={'get_'+k+'_group':lambda k=k:group(replica[k],rank)
                 for k in ('world','ep','tp','dp')}
        with patch.dict(sys.modules,{'vllm.distributed.parallel_state':NS(**classes),
                                     'torch_npu':w._dcat_producers.ops}):
            return operation(w,stage,data)

    def worker(self,engine,local,stage,data):
        return self.invoke(self.groups[engine][local],stage,data,
                           extension.DedicatedWorker.dcat_service)

    def step(self,engine,rank,stage,data):
        assert rank in self.groups[engine]
        return self.invoke(rank,stage,data,extension.DedicatedWorker.dcat_visual_step)

    def instrument(self,method):
        base=getattr(PersistentOperands,method)
        def observed(item):
            self.calls[method]+=1
            result=base(item)
            if self.physical==self.last and self.fault==method:
                raise RuntimeError('CPU_PARTIAL_'+method.upper())
            return result
        return patch.object(PersistentOperands,method,observed)


def through_wire(value):
    return json.loads(json.dumps(value))


class FourWorkers(IsolatedAsyncioTestCase):
    async def run_cycle(self,weight,fault=None,*,idle=False,commands=False):
        with ExitStack() as stack:
            await self.exchange(stack,weight,fault,idle,commands)

    async def exchange(self,stack,weight,fault,idle,commands):
        root=Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        rig=qsa.Replicas()
        rig.setUp()
        stack.callback(rig.doCleanups)
        run='3'*32
        rig.owners=replace(Owners.bind(*ownership.group(2)),service=run)
        name,=projections.WEIGHTS if weight else projections.SCALES
        layers=(3,19) if weight else None
        grant=root/'permit.json'
        stack.enter_context(patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x2',
            DCAT_DEDICATED_TASK='q4-dp-persistent' if weight else 'q4-dp-scales',
            DCAT_DP_WEIGHT_LAYERS='3,19' if weight else '',DCAT_SERVICE_PROFILE='q4',
            DCAT_DISCOVERY_RUN_ID=run,DCAT_SERVICE_TRIAL_FILE=str(grant)))
        sim=Pair(rig,layers,fault,variable=commands)
        stack.enter_context(patch.object(extension,'environment',return_value=root))
        stack.enter_context(patch.object(controller,'lease',in_process))
        stack.enter_context(patch.object(torch,'npu',NS(synchronize=lambda:None),create=True))
        stack.enter_context(patch('fault_injection.b3.service_worker.software',return_value={'sha256':'test'}))
        stack.enter_context(patch('fault_injection.b3.service_projection_snapshots.sample',sim.capacity))
        for method in sim.calls:
            stack.enter_context(sim.instrument(method))
        d=ReplicaDiscovery(sim,sim.args)
        await d.start()
        apis=through_wire([await snapshot(d,[name],phase='startup')])
        census=merge_views(apis)
        gate=NS(root=root,local=d,index=0,confirm=sim.confirm,inflight=0,quarantined=False)
        gate.abort=lambda _:setattr(gate,'quarantined',True)
        controller.save(root/'open',dict(run=run))
        control=controller.PairedControl(gate,census)
        self.assertEqual(control.owners,rig.owners)
        targets={str(r['rank']):r['sites'][name]['witness'] for r in apis[0]['sites']}
        statement=dict(scope='isolated-development',boots=d.boots,expires=int(time.time())+60,
                       targets={name:targets})
        grant.write_text(json.dumps(statement),encoding='utf8')
        grant.chmod(0o400)
        stack.callback(lambda: grant.chmod(0o600) if grant.exists() else None)
        criteria=projections.weight_filter(layers) if weight else projections.FILTER
        if commands:
            gate.completed=0
            shown=through_wire(await control.command('inspect',dict(name=name)))
            self.assertEqual(shown['exit_code'],0,shown.get('code'))
        reply=through_wire(await control.command('enable',dict(owner='dcat-'+'4'*32,
                           name=name,target_filter=criteria)))
        summary=str((reply.get('code'),reply.get('reason'),reply.get('evidence',{}).get('first_refusal')))[:480]
        self.assertFalse(gate.quarantined,summary)
        if commands:
            self.assertEqual(reply['exit_code'],0,summary)
            statement['sha256']=reply['evidence']['permit']
            await self.replay(shown,apis,control,sim,reply,statement,layers,criteria,idle)
        elif fault:
            self.assertEqual(reply['exit_code'],4,summary)
            self.assertEqual(reply['outcome'],'rolled_back' if fault=='install' else 'no_write')
            self.assertTrue(reply['recovery_proven'])
            self.assertEqual(sim.calls['prepare']>0,fault!='host')
            self.assertEqual(sim.calls['install']>0,fault=='install')
            self.assertEqual(sim.log.count('applied'),int(fault=='install'))
            self.assertEqual(sim.log.count('resume_scheduler'),1)
        else:
            self.assertEqual(reply['exit_code'],0,summary)
            statement['sha256']=reply['evidence']['permit']
            queries=[]
            for _ in range(2):
                for w in sim.workers.values():
                    if idle and w._dcat_service_identity['replica']['engine']==1:
                        w.model_runner.execute_model(NS(total_num_scheduled_tokens=0,
                                                        num_scheduled_tokens={}),None,True)
                        continue
                    ids=w.model_runner.req_states.req_id_to_index
                    w.model_runner.execute_model(NS(length=4,num_scheduled_tokens=dict(zip(ids,[3,1],strict=True)),
                                                    total_num_scheduled_tokens=4))
                status=through_wire(await control.command('status',{}))
                self.assertEqual(status['exit_code'],0,status.get('code'))
                queries.append(status)
            sim.delivered=2 if idle else 4
            self.assertEqual(len(status['ranks']),4)
            quiet=list(sim.groups[1]) if idle else []
            for r in status['ranks']:
                if r['rank'] in quiet:
                    self.assertFalse(r['value']['report']['readers'])
                    self.assertEqual(r['value']['report']['replica_axis']['dummy'],2)
                    continue
                self.assertEqual(r['value']['report']['events']['persistent_reads'],
                                 4*(len(layers) if weight else 10))
            # No permission to enable again. An existing binding must still clean.
            grant.chmod(0o600)
            grant.unlink()
            closed=through_wire(await control.command('clean',dict(expected=control.current)))
            self.assertEqual(closed['exit_code'],0,closed.get('code'))
            def review(items,off):
                return persistent_cycle(apis,statement,reply,items,off,weight_layers=layers)
            evidence=review(queries,closed)
            self.assertEqual(evidence['requests'],sim.delivered)
            self.assertEqual(evidence['unobserved'],quiet)
            for fault in ('missing','duplicate','generation'):
                bad=deepcopy(queries)
                if fault=='missing':
                    bad[0]['ranks'].pop()
                elif fault=='duplicate':
                    bad[0]['ranks'][-1]=bad[0]['ranks'][0]
                else:
                    bad[0]['active_key']['key'][2]+=1
                with self.assertRaisesRegex(ValueError,'DP_QUERY_GENERATION'):
                    review(bad,closed)
            mixed=deepcopy(reply)
            mixed['evidence']['applied'][-1]['measurement_only']=True
            with self.assertRaisesRegex(ValueError,'DP_SNAPSHOT_MODE'):
                persistent_cycle(apis,statement,mixed,queries,closed,weight_layers=layers)
            self.assertEqual([x['rank'] for x in evidence['snapshots']],list(d.members))
            bad=deepcopy(queries)
            active=bad[0]['ranks'][0]['value']['report']['reader_routes']
            first=next(iter(active.values()))
            next(iter(first.values()))['rows']+=1
            with self.assertRaisesRegex(ValueError,'ROUTE_RECONCILE'):
                review(bad,closed)
            bad=deepcopy(queries)
            for step in bad:
                for s in step['ranks'][1]['value']['report']['replica_axis']['steps']:
                    s['requests'][0]='c'*64
            with self.assertRaisesRegex(ValueError,'DP_TP_REQUEST_ROWS'):
                review(bad,closed)
            bad=deepcopy(closed)
            bad['evidence']['applied'][-1]['physical_recovery'][0]['byte_equal']=False
            with self.assertRaisesRegex(ValueError,'SNAPSHOT_READBACK'):
                review(queries,bad)
            self.assertEqual(sim.log.count('reset_prefix_cache'),2)
            self.assertEqual(sim.log.count('resume_scheduler'),2)
        for w in sim.workers.values():
            self.assertIsNone(w._dcat_binding._journal)
            self.assertTrue(w._dcat_binding.audit()['bytes_verified'])

    @staticmethod
    def batch_inputs(batch):
        import numpy as np
        counts=list(batch.num_scheduled_tokens.values())
        return NS(req_ids=list(batch.num_scheduled_tokens),num_reqs=len(counts),num_tokens=batch.length,
                  num_draft_tokens=0,idx_mapping_np=np.arange(32-len(counts),32),
                  num_scheduled_tokens=np.array(counts),query_start_loc_np=np.cumsum([0]+counts))

    async def replay(self,shown,apis,control,sim,opened,permit,layers,criteria,idle):
        """CPU fixtures supply transport and responses, never device qualifications."""
        from dcatpfi_tools.records import section
        from test_projection_manifest import release
        name=opened['active_key']['name']
        contract,=[c for c in release()[1]['contracts'] if c['name']==name]
        public=contract['public']
        docs={'open':opened,'show':shown}
        samples=ep_shared_samples()
        for k,wave in enumerate(samples):
            docs['wave-'+str(k)]=[dict(index=x,text='fixture',tokens=[1]*4,input_sha256=str(x),
                                       response={'choices':[dict(index=0,token_ids=[1]*4)]})
                                   for x in wave]
            for w in sim.workers.values():
                runner=w.model_runner
                engine=w._dcat_service_identity['replica']['engine']
                ids=[f'{k}-{i}' for i in range(len(wave)) if (0 if idle else (i+k)%2)==engine]
                runner.req_states.req_id_to_index={v:i for i,v in enumerate(ids,32-len(ids))}
                if ids:
                    counts=dict.fromkeys(ids,2)
                    runner.execute_model(NS(length=2*len(ids),num_scheduled_tokens=counts,
                                            total_num_scheduled_tokens=2*len(ids)))
                else:
                    runner.execute_model(NS(total_num_scheduled_tokens=0,num_scheduled_tokens={}),None,True)
            sim.delivered+=len(wave)
            control.gate.completed=sim.delivered
            docs['query-'+str(k)]=through_wire(await control.command('status',{}))
        docs['clean']=through_wire(await control.command('clean',dict(expected=control.current)))
        self.assertEqual(docs['clean']['exit_code'],0)
        for stage in ('idle','final'):
            docs[stage]=through_wire(await control.command('status',{}))
        docs['base']=docs['restored']=docs['wave-0']
        cfe=layers is None
        label=('cfe-' if cfe else 'dcat-')+public.split('.')[-1]+'-'
        prog,selector=('dcatpfi-registry',section(public)) if cfe else ('dcat',public)
        for stage in ('show','open','clean',*('query-'+str(i) for i in range(len(samples)))):
            verb={'show':'show','open':'enable' if cfe else 'inject','clean':'disable' if cfe else 'clean'}
            argv=[prog,verb.get(stage,'status' if cfe else 'query'),selector]
            if stage=='open':
                argv+=['--module-glob',criteria['module_glob']]
                if layers:
                    argv+=['--layers',criteria['layers']]
            docs[stage+'-command']=dict(argv=argv,exit=0)

        def check():
            return review_cycle(lambda s:docs[s.removeprefix(label)],apis,permit,contract,cfe,
                                capacity=True,barriers=True,replica_owners=control.owners,weight_layers=layers)
        evidence=check()
        from tools.service_validation.paired_q4 import cycle as paired_cycle
        from fault_injection.b3 import service_projection_plan as plan
        # A checkout lacks the wheel RECORD. Only use the source fixture
        # in a checkout. Installed cases resolve through the real RECORD.
        def evaluate(reader):
            return paired_cycle(reader,apis,permit,variant=name,public=public,program=prog,
                                owners=control.owners,weight_layers=layers)
        reader=lambda s:docs[s.removeprefix(label)]
        from contextlib import nullcontext
        source=Path(plan.__file__).resolve().parents[2]/'pyproject.toml'
        with (patch.object(plan,'installed',release) if source.is_file() else nullcontext()):
            reviewed=evaluate(reader)
            rows=reviewed.pop('replica_readers')
            self.assertEqual([x['rank'] for x in rows],list(control.owners.members))
            self.assertEqual([x['engine'] for x in rows],[0,0,1,1])
            self.assertEqual([x['valid'] for x in rows[::2]],[x['valid'] for x in rows[1::2]])
            self.assertEqual(sum(x['valid'] for x in rows[::2]),sim.delivered*2)
            self.assertEqual(evidence,reviewed)
            from tools.service_validation.replica_projection_review import replica_readers
            dispatch=opened['evidence']['discovery'][str(control.owners.members[0])]['dispatch']
            workers=apis[0]['identity']
            last=docs['query-'+str(len(samples)-1)]
            def summarize(reply,owners=control.owners):
                return replica_readers(evidence,workers,dispatch,reply,owners=owners)
            self.assertEqual(summarize(last),rows)
            # Slot 31 is a valid local slot. Losing the owner table cannot
            # silently switch this four-member ledger back to a TP1 proof.
            axis=lambda reply,i:reply['ranks'][i]['value']['report']['replica_axis']['steps']
            self.assertIn(31,axis(last,0)[0]['slots'])
            with self.assertRaisesRegex(ValueError,'REPLICA_OWNERS_REQUIRED'):
                summarize(last,None)
            drift=deepcopy(last)
            drift['ranks'][1]['rank']=drift['ranks'][0]['rank']
            with self.assertRaisesRegex(ValueError,'RANK'):
                summarize(drift)
            drift=deepcopy(last)
            drift['ranks'].pop()
            with self.assertRaisesRegex(ValueError,'REPLICA_ROSTER'):
                summarize(drift)
            drift=deepcopy(last)
            drift['identity'][1]['boot']='stale'
            with self.assertRaisesRegex(ValueError,'REPLICA_READER_IDENTITY'):
                summarize(drift)
            drift=deepcopy(last)
            axis(drift,1)[0]['slots'][0]=32
            with self.assertRaisesRegex(ValueError,'DP_QUERY_ROWS'):
                summarize(drift)
            drift=deepcopy(last)
            axis(drift,1)[0]['requests'][0]='b'*64
            with self.assertRaisesRegex(ValueError,'DP_TP_REQUEST_ROWS'):
                summarize(drift)
            if not idle:
                drift=deepcopy(last)
                for i in (2,3):
                    axis(drift,i)[0]['requests'][0]=axis(drift,0)[0]['requests'][0]
                with self.assertRaisesRegex(ValueError,'DP_QUERY_TRAFFIC'):
                    summarize(drift)
            with self.assertRaisesRegex(ValueError,'EXPLICIT_SCOPE'):
                other=label.replace('cfe-','dcat-') if cfe else label.replace('dcat-','cfe-')
                paired_cycle(lambda s:docs[s.removeprefix(other)],apis,permit,variant=name,public=public,
                             program='dcat' if cfe else 'dcatpfi-registry',owners=control.owners,
                             weight_layers=layers)
        self.assertEqual(sum(evidence['waves'][-1]['engines']),sim.delivered)
        self.assertEqual(evidence['change_on_all_paths'],not idle)
        self.assertFalse(evidence['qualification_granted'])
        docs['query-4-command']['argv'][-1]='different'
        with self.assertRaisesRegex(ValueError,'DP_CLI_TARGET'):
            check()
        docs['query-4-command']['argv'][-1]=selector
        docs['query-3']['ranks'][-1]['value']['request_count']+=1
        with self.assertRaisesRegex(ValueError,'DP_COMPLETED_COUNT'):
            check()

    async def test_read_full_commands_and_resolved_sites(self):
        for weight in (True,False):
            with self.subTest(weight=weight):
                await self.run_cycle(weight,idle=not weight,commands=True)

    async def test_selected_weights_and_derived_scales(self):
        for weight in (True,False):
            with self.subTest(weight=weight):
                await self.run_cycle(weight)

    async def test_peer_dummy_does_not_count_as_read(self):
        await self.run_cycle(True,idle=True)

    async def test_capacity_and_rollback(self):
        for fault in ('host','prepare','install'):
            with self.subTest(fault=fault):
                await self.run_cycle(True,fault)

class DedicatedLayout(IsolatedAsyncioTestCase):
    def test_single_front_two_engines(self):
        for model,width in (('q4',2),('v41',8)):
            mode=f'isolated-{model}-2x{width}'
            with patch.dict(os.environ,DCAT_DEDICATED_DP=mode,DCAT_SERVICE_PROFILE=model,
                    DCAT_DEDICATED_TASK='visual',DCAT_TP_PROFILE='',DCAT_QUANT_SAMPLE=''), \
                    patch.object(controller,'verified_stack',return_value='checked'):
                args=dict(port=19726,host='127.0.0.1',tensor_parallel_size=width,
                    data_parallel_size=2,data_parallel_size_local=2,pipeline_parallel_size=1,
                    enforce_eager=True,enable_expert_parallel=True,load_format='auto',
                    worker_extension_cls=extension.__name__+'.DedicatedWorker',
                    middleware=[controller.__name__+'.Middleware'],api_server_count=1)
                self.assertEqual(controller.validate(NS(**args)),'checked')
                for k,v in dict(api_server_count=2,tensor_parallel_size=1,
                        data_parallel_size_local=1,data_parallel_size=1,
                        enable_expert_parallel=False,pipeline_parallel_size=2,enable_dbo=True,
                        load_format='dummy',middleware=[],enforce_eager=False).items():
                    with self.subTest(model=model,changed=k), self.assertRaises(ValueError):
                        controller.validate(NS(**{**args,k:v}))
                for extra in (dict(DCAT_QUANT_SAMPLE='isolated'),dict(DCAT_TP_PROFILE='isolated'),
                              dict(DCAT_DEDICATED_TASK='unsupported'),
                              dict(DCAT_SERVICE_PROFILE='other')):
                    with patch.dict(os.environ,extra), self.assertRaises(ValueError):
                        controller.validate(NS(**args))
                if model=='v41':
                    with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-dp-scales'), \
                            self.assertRaisesRegex(ValueError,'PAIRED_TASK_SCOPE'):
                        controller.validate(NS(**args))
