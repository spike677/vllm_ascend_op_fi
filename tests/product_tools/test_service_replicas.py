"""DP2 read-only worker census and dual-engine evidence, without an NPU."""
import asyncio
from copy import deepcopy
import json
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcatpfi_tools.service_control import Controller
from dcatpfi_tools import service_discovery as view
from dcatpfi_tools.service_replicas import ReplicaDiscovery, merge_views, observed_groups
from dcatpfi_tools.service_transition_evidence import Transition, review_replicas


def group(ranks, rank):
    return NS(ranks=ranks, rank=rank, rank_in_group=ranks.index(rank), world_size=len(ranks))


def parallel(width, dp):
    return NS(tensor_parallel_size=width, data_parallel_size=2, data_parallel_rank=dp,
              enable_expert_parallel=True, pipeline_parallel_size=1, enable_dbo=False,
              enable_elastic_ep=False, prefill_context_parallel_size=1,
              decode_context_parallel_size=1, data_parallel_hybrid_lb=False,
              data_parallel_external_lb=False)


def topology(width, dp, local):
    # Deliberately non-contiguous ranks, different world and EP orders and
    # repeated local worker labels across engines.
    world = [4*i+7 for i in range(2*width)]
    ranks = [world[i::2][::-1] for i in range(2)]
    rank = ranks[dp][local]
    return observed_groups(local, parallel(width, dp), group(world, rank), group(ranks[dp], rank),
                           group([g[local] for g in ranks],rank), group(world[::-1],rank))


class MockCore:
    client_count, client_index = 1, 0
    engine_ranks_managed = (1, 0)
    core_engines = (b'\x01\x00', b'\x00\x00')

    def __init__(self, width=2):
        self.width = width
        self.vllm_config = NS(parallel_config=parallel(width, 0))
        self.engine_core = self
        self.log = []
        self.mutate = lambda rows: rows
        self.args = NS(port=8181 if width <= 2 else 8020, enable_expert_parallel=True,
                       tensor_parallel_size=width, api_server_count=None, enforce_eager=True,
                       data_parallel_size=2, pipeline_parallel_size=1,
                       worker_extension_cls=view.WORKER, middleware=[view.MIDDLEWARE])

    def worker(self, engine, local, stage, data):
        g = topology(self.width, engine, local)
        r = dict(ok=True, stage=stage, rank=g['rank'], engine=engine,
                 boot='boot%d' % g['rank'], run=g['run'])
        if stage == 'identity':
            return dict(r, identity=dict(rank=g['rank'], boot=r['boot'], tp=g['tp'], ep=g['ep'],
                replica=g, profile=g['profile'], plugin=False, measure=False, eager=True,
                runtime=dict(dp=2, tp_size=self.width, ep_enabled=True,
                             model_role='qkv' if self.width <= 2 else 'index_query'),
                software=dict(sha256='digest'), versions={}, hardware='CPU', capacity=32,
                prefix=True, async_scheduling=True))
        assert data['boots'][str(g['rank'])] == r['boot']
        if stage == 'status':
            return dict(r, trace=None, binding=None, report=dict(idle=True,pins=0))
        return dict(r, sites={n:dict(reason='DP2_READ_ONLY') for n in data['names']})

    async def call_utility_all_async(self, method, rpc, timeout, args, kwargs):
        assert (method, rpc, kwargs) == ('collective_rpc', 'dcat_service', None)
        stage, payload = args
        self.log.append(stage)
        return self.mutate([[self.worker(e, i, stage, payload) for i in reversed(range(self.width))]
                            for e in self.engine_ranks_managed])

    async def collective_rpc(self, *a, **kw):
        raise AssertionError('single-result utility used')


class TestDiscovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for context in [patch.dict(os.environ, DCAT_SERVICE_PROFILE='q4', DCAT_DISCOVERY_RUN_ID='c'*32),
                        patch('fault_injection.b3.service_worker.software', return_value={'sha256':'digest'})]:
            context.start()
            self.addCleanup(context.stop)

    async def capture(self, engine):
        view.validate(engine.args)
        ctl=ReplicaDiscovery(engine, engine.args)
        await ctl.start()
        return await view.snapshot(ctl,['projection'],phase='startup')

    async def test_layout_and_utility(self):
        for width, profile in [(2,'q4'),(8,'v41')]:
            os.environ['DCAT_SERVICE_PROFILE']=profile
            engine=MockCore(width)
            record=await self.capture(engine)
            result=merge_views([json.loads(json.dumps(record))])
            self.assertEqual(engine.log, ['identity','resolve','status'])
            self.assertEqual(len(result['boots']), width*2)
            self.assertFalse(result['control_enabled'] or result['qualification_granted'])
            self.assertEqual([x['replica']['worker_rank'] for x in record['identity']],list(range(width))*2)
            with self.assertRaisesRegex(RuntimeError, 'MULTIPLE_ENGINES'):
                Controller(engine)

    async def test_dense_independent_engines_use_local_collectives(self):
        from dcatpfi_tools.service_replicas import control_groups, verify_identity
        from fault_injection.b3.service_snapshot_ownership import Owners
        from dcatpfi_tools.effect_client import _members
        for width in (1,2):
            engine=MockCore(width)
            pc=engine.vllm_config.parallel_config
            engine.args.enable_expert_parallel=pc.enable_expert_parallel=False
            pc.reconfigure_for_independent_dp_rank=lambda: None
            engine.vllm_config.model_config=NS(is_moe=False)
            original=engine.worker
            def dispatch(index, local, stage, data):
                self.assertEqual((stage,data), ('identity',{'independent_dp':2}))
                row=original(index,local,stage,data)
                x=row['identity']
                cfg=NS(model_config=NS(is_moe=False), parallel_config=NS(data_parallel_size=1,
                    data_parallel_rank=0,enable_expert_parallel=False,data_parallel_index=index))
                tp=list(range(width))
                remote=control_groups(cfg,dict(rank=local,engine=0,tp=tp,world=tp,dp=[local],
                    run='c'*32,worker_rank=local,profile='q4',ep=None),2)
                self.assertEqual(remote['physical']['tp'],tp)
                self.assertEqual(remote['physical']['rank'],local)
                x['boot']=row['boot']=format(remote['rank']+1,'032x')
                x.update(replica=remote,rank=remote['rank'],tp=remote['tp'],ep=None)
                x['runtime'].update(dp=1,ep_enabled=False)
                row.update(rank=x['rank'])
                return row
            engine.worker=dispatch
            discovery=ReplicaDiscovery(engine,engine.args)
            await discovery.start()
            self.assertEqual(discovery.members,tuple(range(2*width)))
            self.assertEqual(_members([dict(x['replica'],boot=x['boot']) for x in discovery.identity]),
                             'all_groups')
            census=dict(api_count=1,apis=[0],phase='startup',lb='internal',width=width,
                tp=discovery.groups,boots={x['rank']:x['boot'] for x in discovery.identity},
                ep=None,run='c'*32)
            self.assertEqual(Owners.bind(census,discovery.identity).members,discovery.members)
            by_engine=await discovery._collect('identity',{'independent_dp':2})
            for change in ('missing','physical','runtime','index'):
                rows=deepcopy(by_engine)
                other=rows[1][0]['identity']
                if change=='missing':
                    del other['replica']['physical']
                elif change=='physical':
                    other['replica']['physical']['dp']=[99]
                elif change=='runtime':
                    other['runtime']['dp']=2
                else:
                    other['replica']['engine']=0
                with self.assertRaises(ValueError):
                    verify_identity(discovery.front,rows,'digest')

    def test_reject_unproven_independent_rank(self):
        from dcatpfi_tools.service_replicas import control_groups
        pc=NS(enable_expert_parallel=False,data_parallel_size=1,data_parallel_rank=0)
        config=NS(parallel_config=pc,model_config=NS(is_moe=False))
        group=dict(engine=0,rank=0,world=[0],tp=[0],dp=[0])
        self.assertIs(control_groups(config,group,None),group)
        for i in (None,-1,False,2):
            pc.data_parallel_index=i
            with self.assertRaises(ValueError):
                control_groups(config,group,2)
        pc.data_parallel_index=1
        for field,value in (('enable_expert_parallel',True),('data_parallel_size',2),
                            ('data_parallel_rank',1)):
            with patch.object(pc,field,value), self.assertRaises(ValueError):
                control_groups(config,group,2)
        config.model_config.is_moe=True
        with self.assertRaises(ValueError):
            control_groups(config,group,2)

    def test_dense_http_partial_even_with_identical_physical_ranks(self):
        from dcatpfi_tools.effect_worker import _http_groups
        from dcatpfi_tools.effect_client import _members
        pc=NS(data_parallel_size=1,enable_expert_parallel=False,enable_elastic_ep=False,
              elastic_ep_max_dp_size=2,data_parallel_rank=0,reconfigure_for_independent_dp_rank=lambda:None)
        config=NS(parallel_config=pc,model_config=NS(is_moe=False))
        for width in (1,2):
            rows=[]
            for index in range(2):
                pc.data_parallel_index=index
                for rank in range(width):
                    tp=list(range(width))
                    physical=dict(engine=0,rank=rank,tp=tp,world=tp,dp=[rank])
                    reply=_http_groups(config,physical)
                    self.assertEqual(physical['world'],tp)
                    self.assertEqual(reply['rank'],index*width+rank)
                    rows.append(dict(reply,boot=format(1+len(rows),'032x')))
            self.assertEqual(_members(rows[:width]),'first_group_only')
            self.assertEqual(_members(rows),'all_groups')
        for field,value in [('data_parallel_index',2),('elastic_ep_max_dp_size',True),
                            ('enable_elastic_ep',True),('elastic_ep_max_dp_size',None)]:
            with self.subTest(field=field),patch.object(pc,field,value), self.assertRaises(ValueError):
                _http_groups(config,physical)
        pc.data_parallel_index=0
        pc.elastic_ep_max_dp_size=1
        self.assertIs(_http_groups(config,physical),physical)

    async def test_sampler_per_independent_engine(self):
        from fault_injection.b3.service_catalogue import SAMPLING_NAME as name, SAMPLING, model_contract
        from fault_injection.b3.service_sampling_site import CDF_SITE
        from dcatpfi_tools.service_control import RECIPES
        spec=model_contract(RECIPES[name],'q4')
        rows=[]
        for rank in range(4):
            tp=[0,1] if rank<2 else [2,3]
            site=dict(site=CDF_SITE,branch='categorical',witness='ok',permit='ok',
                      method='Q4Sampling',role=SAMPLING.key,replica='proof',operands='proof',
                      ownership=dict(members=tp,member=rank%2,layout='unsharded_sampler'),
                      dispatch=dict(model='q4',mode=spec.mode,gain=spec.gain,version=spec.version,
                                    consumer=SAMPLING.reader('q4')))
            rows.append(dict(rank=rank,ok=True,sites={name:site}))
        async def rpc(*args,**kwargs):
            return rows
        ctl=NS(members=(0,1,2,3),groups={0:[0,1],1:[2,3]},front=dict(independent=True,dp=2),rpc=rpc)
        self.assertEqual((await Controller.resolve(ctl,[name]))[name]['site'],CDF_SITE)
        site['ownership']['members']=[0,1]
        self.assertIn('SAMPLER_GROUP_IDENTITY',(await Controller.resolve(ctl,[name]))[name]['reason'])
        site['ownership']['members']=[2,3]
        site['branch']='kernel_override'
        self.assertIn('SAMPLER_ENGINE_DRIFT',(await Controller.resolve(ctl,[name]))[name]['reason'])

    def test_declared_encoder_cache_uses_pinned_runner_abi(self):
        from dcatpfi_tools import service_dedicated as ctl, service_dedicated_worker as worker
        obj=NS(encoder_cache={},tmp_encoder_cache={},cpu_encoder_cache={},cached={},
               _pending_encoder_cache_copies=[],reset_encoder_cache=lambda:None)
        group=NS(members=(0,1),identity=[dict(rank=i,runtime=dict(runner='v1')) for i in range(2)],v41=False)
        with patch.object(worker,'linear_release',return_value=True), \
                patch.object(ctl,'linear_release',return_value=True), \
                patch('fault_injection.b3.service_admission.runner_api',return_value='v1') as api:
            def ready(empty=True):
                return ctl.PairedControl.cache_ready(group,dict(encoder=worker.encoder_receipt(obj)),empty=empty)
            self.assertTrue(ready())
            obj.cached['entry']=True
            self.assertFalse(ready())
            self.assertTrue(ready(empty=False))
            obj._pending_encoder_cache_copies.append('pending')
            self.assertFalse(ready(empty=False))
            obj._pending_encoder_cache_copies.clear()
            obj.cached.clear()
            group.identity[1]['runtime']['runner']='v2'
            self.assertFalse(ready())
            for invalid in ('v2','unknown'):
                api.return_value=invalid
                with self.assertRaisesRegex(ValueError,'PATCH_CACHE_'):
                    worker.encoder_receipt(obj)

    def test_dense_mrv1_admits_only_registered_sampler(self):
        from fault_injection.b3.bindings import linear
        from fault_injection.b3.service_catalogue import SAMPLING_NAME as name, SAMPLING
        other='projection.input_buffer_swap'
        runtime=dict(runner='v1',eager=True,pp=1,pcp=1,dcp=1,dbo=False,lora=False,
                     external_kv=False,speculative=False)
        identity=dict(model_release='m',runtime=runtime,
                      operations={n:dict(status='candidate') for n in (name,other)})
        release=NS(native_document={'layer_roles':{'roles':{SAMPLING.key:{}}}},reference=lambda:'m')
        with patch.object(linear,'linear_release',return_value=release), \
                patch('fault_injection.b3.service_worker.candidate',return_value='resolved') as sample:
            runner=NS()
            self.assertEqual(linear.candidate(runner,identity,name),'resolved')
            sample.assert_called_once_with(runner,identity,SAMPLING)
            with self.assertRaisesRegex(ValueError,'LINEAR_DEPLOYMENT'):
                linear.candidate(runner,identity,other)
            runtime['speculative']=True
            with self.assertRaisesRegex(ValueError,'LINEAR_DEPLOYMENT'):
                linear.candidate(runner,identity,name)

    async def test_second_engine(self):
        for failure in ('reject','missing','duplicate','wrong group','stale','service','drift','duplicate boot',
                        'wrong tp', 'wrong ep', 'new wheel', 'local id','false rank','permit','lease'):
            engine=MockCore()
            def mutate(rows):
                row = rows[0][0]  # second engine is first in this transport
                x = row.get('identity')
                if failure=='missing':
                    return rows[1:]
                if failure=='duplicate':
                    return [rows[1],rows[1]]
                if x:
                    if failure=='reject': row['ok']=False
                    if failure=='wrong group': x['replica']['dp'].reverse()
                    if failure=='duplicate boot': x['boot']=row['boot']=rows[1][0]['boot']
                    if failure=='wrong tp': x['tp'].reverse()
                    if failure=='wrong ep': x['ep'].reverse()
                    if failure=='new wheel': x['software']['sha256']='different'
                    if failure=='local id': x['replica']['worker_rank']=0
                    if failure=='false rank': row['rank']=False
                elif row['stage']=='status':
                    if failure=='lease': row['report']['pins']=1
                    if failure=='stale': row['boot']='old'
                    if failure=='service': row['run']='d'*32
                    if failure=='drift': engine.core_engines=engine.core_engines[::-1]
                elif failure=='permit':
                    row['sites']['projection']['permit']='fake'
                return rows
            engine.mutate=mutate
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                await self.capture(engine)

    async def test_full_frontend_inventory(self):
        engine=MockCore()
        engine.client_count=2
        a=await self.capture(engine)
        engine.client_index=1
        with patch('os.getpid',return_value=os.getpid()+1):
            b=await self.capture(engine)
        self.assertEqual(merge_views([b,a])['apis'],[0,1])
        with self.assertRaises(ValueError):merge_views([a])
        with self.assertRaises(ValueError):merge_views([a,a])
        engine.args.port=8182
        os.environ['DCAT_DISCOVERY_RUN_ID']='e'*32
        with self.assertRaises(ValueError):merge_views([a, await self.capture(engine)])

    async def test_phases_and_frontend_boot(self):
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        engine=MockCore()
        engine.client_count=2
        starts=[]
        ends=[]
        for i in range(2):
            engine.client_index=i
            with patch('os.getpid',return_value=600+i),TemporaryDirectory() as folder:
                ctl=ReplicaDiscovery(engine,engine.args)
                await ctl.start()
                with self.assertRaisesRegex(ValueError,'PHASE'):
                    await view.snapshot(ctl,['projection'])
                start=await view.snapshot(ctl,['projection'],phase='startup')
                view.save(Path(folder),'startup',start)
                end=await view.snapshot(ctl,['projection'],phase='before_stop')
                raw=(Path(folder)/'discovery-startup.json').read_bytes()
                end['startup_sha256']=sha256(raw).hexdigest()
                starts.append(json.loads(raw))
                ends.append(json.loads(json.dumps(end)))
                with self.assertRaisesRegex(ValueError,'PHASE'):
                    view.save(Path(folder),'shutdown',end)
        self.assertEqual(merge_views(ends[::-1],startup=starts)['phase'],'before_stop')
        with self.assertRaisesRegex(ValueError,'STARTUP_REQUIRED'):merge_views(ends)
        with self.assertRaisesRegex(ValueError,'PHASE'):merge_views([starts[0],ends[1]])
        for key in ('operation','phase','api_pid','api_boot'):
            bad=deepcopy(starts)
            for item in bad:
                del item[key]
            with self.assertRaises(ValueError):merge_views(bad)
        for field in ('api_boot','api_pid'):
            bad=deepcopy(starts)
            bad[1][field]=bad[0][field]
            with self.assertRaisesRegex(ValueError,'API_PROCESS'):merge_views(bad)
        for field,value in [('api_pid',700),('api_boot','b'*32),('operation','lost'),
                            ('phase','shutdown'),('startup_sha256',ends[0]['startup_sha256'])]:
            bad=deepcopy(ends)
            bad[1][field]=value
            with self.assertRaises(ValueError):merge_views(bad,startup=starts)
        changed=deepcopy(starts)
        changed[1]['status'][0]['encoder']={'caches':{}}
        with self.assertRaisesRegex(ValueError,'STARTUP_DRIFT'):merge_views(ends,startup=changed)

    async def test_only_scoped(self):
        engine=MockCore()
        with self.assertRaises(ValueError):
            await self.capture(MockCore(8))
        for k,v in [('enable_dbo', True),('enable_elastic_ep',True),
                    ('prefill_context_parallel_size',2),('pipeline_parallel_size',2),
                    ('decode_context_parallel_size',2),('data_parallel_size',3)]:
            with patch.object(engine.vllm_config.parallel_config,k,v), self.assertRaises(ValueError):
                await self.capture(engine)
        engine.engine_ranks_managed=(0,)
        with self.assertRaises(ValueError):await self.capture(engine)

    async def test_timeout_and_no_writes(self):
        engine=MockCore()
        ctl=ReplicaDiscovery(engine, engine.args, timeout=.02)
        await ctl.start()
        with self.assertRaisesRegex(ValueError,'OPERATION'):await ctl.rpc('applied')
        engine.call_utility_all_async=lambda *args:asyncio.sleep(10)
        with self.assertRaises(asyncio.TimeoutError):await ctl.rpc('status')

    async def test_offline_control_receipts(self):
        for width, profile in [(2,'q4'),(8,'v41')]:
            os.environ['DCAT_SERVICE_PROFILE']=profile
            snapshot=await self.capture(MockCore(width))
            census=merge_views([snapshot])
            ctx=Transition(census['run'],3,'owner',snapshot['members'],True,True,False,'disable')
            engines={0:'one',1:'two'}
            replies=[]
            for e, ranks in census['tp'].items():
                common=dict(ctx.stamp(), ok=True, stage='applied', engine=e)
                workers=[dict(common,rank=i,boot=census['boots'][i],synchronized=True,active_readers=0,
                    pending_streams=0,pending_outputs=0,async_scheduling=True,bytes_verified=True,
                    restored=True,idle_audit=True,leases=0,bindings=0,owners=0,hooks=0,
                    local_cache_isolated=True) for i in ranks]
                replies.append(dict(common,boot=engines[e],workers=workers,mode='wait',pause_acquired=True,
                   exclusive_control=True,admission_closed=True,paused=True,wait_complete=True,has_work=False,
                   requests=0,batch_queue=0,async_results=0,active_sequences=0,
                   prefix_reset=dict(success=True,reset_external=False,reset_running_requests=False,
                                     reusable_old_blocks=0,live_old_readers=0)))
            def review(rows):
                return review_replicas(ctx,census,engines,rows,stage='applied')
            out=review(replies[::-1])
            self.assertEqual(out['engines'],{0:width,1:width})
            self.assertFalse(out['business_hits_proven'] or out['resume_allowed'])
            for bad in (replies[:1],replies[:1]*2,[replies[0],None]):
                with self.assertRaises(ValueError):review(bad)
            for k,v in [('ok',False),('requests',1),('generation',2),('service','other'),('owner','other'),
                        ('boot','one'),('pause_acquired',False),('has_work',True),('prefix_reset',{}),
                        ('batch_queue',2),('workers',[])]:
                bad=deepcopy(replies)
                bad[1][k]=v
                with self.subTest(engine=k),self.assertRaises(ValueError):review(bad)
            for k,v in [('ok',False),('bytes_verified',False),('leases',1),('restored',False),
                        ('boot','old'),('pending_outputs',1),('engine',0),('local_cache_isolated',False)]:
                bad=deepcopy(replies)
                bad[1]['workers'][0][k]=v
                with self.subTest(rank=k),self.assertRaises(ValueError):review(bad)

class PrefixPolicy(unittest.TestCase):
    def test_disabled_prefix_still_invalidates_encoder(self):
        from dcatpfi_tools import service_dedicated as d
        calls=[]
        async def call(method,*args):
            calls.append((method,args))
            return [None,None] if 'encoder' in method else [True,True]
        for branch in ('settings','native_ep','joint_routes','linear_release'):
            values={k:(lambda value=k==branch:value) for k in ('settings','native_ep','joint_routes','linear_release')}
            with patch.multiple(d,**values):
                for action in ('enable','disable'):
                    ev={'action':action}
                    calls.clear()
                    asyncio.run(d.reset_caches(call,ev,prefix=False,single=False))
                    self.assertTrue(ev['prefix_disabled'])
                    self.assertEqual(calls,[('reset_encoder_cache',())])
                calls.clear()
                asyncio.run(d.reset_caches(call,{},prefix=True,single=False))
                self.assertEqual(calls,[('reset_prefix_cache',(False,False)),('reset_encoder_cache',())])
                for value in (None,0,1,'false'):
                    with self.assertRaisesRegex(ValueError,'UNKNOWN_PREFIX'):
                        asyncio.run(d.reset_caches(call,{},prefix=value,single=False))
