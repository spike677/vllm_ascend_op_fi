"""Offline DP2 exercise of a clean wheel. Two engine processes, simulated worker objects.

Run the copied script using Python -I -B -S in an isolated test directory.
The full metadata fixture is a reference from a previous parser run, not
preflight of the wheel under test, and is never modified by this exercise.
"""
import asyncio
import hashlib
from importlib import metadata
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch
import zipfile


def check(value, reason):
    if not value:
        raise ValueError(reason)


ROOT = Path(__file__).resolve().parent
check(sys.flags.isolated and 'PYTHONPATH' not in os.environ and
      not any(k.startswith('DCAT_SERVICE_') for k in os.environ), 'ISOLATION')
sys.path.insert(0, str(ROOT))
import installed_tp8_21 as reference
from test_service_replicas import MockCore, parallel, topology, group
from dcatpfi_tools.service_discovery import ReadOnlyWorker, discover
from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3.service_worker import RECIPES


# This port exists only as a simulated identity, never as a listening socket.
CASES = [('q4', 18001, 1), ('q4', 8181, 2), ('q4', 8182, 2), ('v41', 8020, 8)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def installation():
    wheel, = ROOT.glob('*.whl')
    check(reference.FULL, 'MODEL_REFERENCE')
    with zipfile.ZipFile(wheel) as archive:
        files = [n for n in archive.namelist() if n.endswith('.py')]
        check(all(archive.read(n) == (ROOT/'installed'/n).read_bytes() for n in files), 'SOURCE')
    for name in ('dcatpfi_tools.service_discovery','dcatpfi_tools.service_replicas',
                 'fault_injection.b3.service_worker'):
        check(Path(sys.modules[name].__file__).resolve().is_relative_to(ROOT/'installed'), 'REPO')
    return dict(wheel=digest(wheel), sources=len(files), metadata=reference.REFERENCE['metadata'],
                reference_only_wheel=reference.REFERENCE['reference_wheel'])


def activate(worker, g):
    rank = g['rank']
    sys.modules['torch_npu'] = worker.model_runner.ops
    ps = sys.modules['vllm.distributed.parallel_state']
    for k in ('tp', 'ep', 'dp', 'world'):
        setattr(ps, 'get_'+k+'_group', lambda k=k:group(g[k], rank))


def serve(index, connection):
    reference.torch.set_num_threads(1)
    installation()
    os.environ['VLLM_PLUGINS']='ascend'
    core = sys.modules['vllm.v1.engine.core'] = ModuleType('vllm.v1.engine.core')
    core.EngineCoreProc = type('BareEngine', (), {})
    version = metadata.version
    def stub(name):
        return 'cpu-standin' if name in ('torch-npu','vllm','vllm-ascend') else version(name)
    workers=[]
    launch=None
    while True:
        task=connection.recv()
        if task is None:
            return
        try:
            stage, data, width, profile, run = task
            os.environ.update(DCAT_SERVICE_PROFILE=profile, DCAT_DISCOVERY_RUN_ID=run)
            # Every API sees the same workers until the test moves to the next launch.
            if launch != (run, profile, width):
                check(stage == 'identity', 'NO_LAUNCH')
                launch=None
                workers.clear()
                for local in range(width):
                    g=topology(width,index,local)
                    instance,proj=reference.build(g['rank'],g['tp'],profile=='v41')
                    if width==1:
                        # The archived TP2 fixture supplies one local KV head.
                        # TP1 owns both heads and the complete query and gate.
                        t=reference.torch
                        proj.output_partition_sizes=[8192,512,512]
                        proj.weight=t.nn.Parameter(t.ones((2048,9216),dtype=t.int8),requires_grad=False)
                        proj.weight_scale=t.nn.Parameter(t.ones(9216,dtype=t.bfloat16),requires_grad=False)
                        proj.weight_scale_fp32=proj.weight_scale.detach().float()
                    worker=ReadOnlyWorker()
                    worker.rank=local
                    worker.model_runner=instance.model_runner
                    worker.model_runner.vllm_config.parallel_config=parallel(width,index)
                    workers.append((g,worker))
                launch=(run,profile,width)
            rows=[]
            with patch.object(metadata,'version',stub):
                for g, worker in workers:
                    activate(worker,g)
                    answer=worker.dcat_service(stage,data)
                    check(getattr(worker,'_dcat_binding',None) is None and
                          getattr(worker,'_dcat_tap',None) is None, 'UNEXPECTED_BINDING')
                    rows.append(answer)
            connection.send((None,rows[::-1]))
        except Exception as error:
            connection.send((type(error).__name__+':'+str(error)[:250], None))


class Engines(MockCore):
    async def call_utility_all_async(self, method, rpc, timeout, args, kwargs):
        check((method,rpc,kwargs)==('collective_rpc','dcat_service',None), 'RPC')
        stage, data=args
        check(stage in ('identity','resolve','status'), 'OPERATION')
        self.log.append(stage)
        for p in self.connections:
            p.send((stage,data,self.width,os.environ['DCAT_SERVICE_PROFILE'],
                    os.environ['DCAT_DISCOVERY_RUN_ID']))
        result=[]
        for e in self.engine_ranks_managed:
            p=self.connections[e]
            check(p.poll(timeout),'ENGINE_UNAVAILABLE')
            error, items=p.recv()
            check(not error, error)
            result.append(items)
        return result


async def census(profile, port, width, connections, folder):
    engine=Engines(width)
    engine.args.port=port
    engine.connections=connections
    app=NS(state=NS(engine_client=engine,args=engine.args),routes=[])
    os.environ.update(DCAT_SERVICE_PROFILE=profile,DCAT_DISCOVERY_RUN_ID=os.urandom(16).hex(),
                      DCAT_DISCOVERY_DIR=str(folder),VLLM_PLUGINS='ascend')
    output,ctl,names=await discover(app)
    raw=output/'discovery-startup.json'
    record=json.loads(raw.read_bytes())
    joined=merge_views([record])
    check(engine.log==['identity','resolve','status'] and set(names)==set(RECIPES),'COMMANDS')
    check(len({x['pid'] for x in record['identity']})==2,'ENGINE_PROCESSES')
    name=reference.NAME
    owners=[]
    v41=profile=='v41'
    layer=reference.REFERENCE['first'] if v41 else 3
    site=f'language_model.model.layers.{layer}.self_attn.'+('indexer.wq_b' if v41 else 'qkv_proj')
    witnesses=set()
    for row, identity in zip(record['sites'], record['identity']):
        item=row['sites'][name]
        check(item.get('site')==site and item.get('candidate_only') is True
              and item['reason']=='DP2_READ_ONLY', 'SELECTION '+str(item.get('reason')))
        witnesses.add(item['witness'])
        pos=identity['tp'].index(identity['rank'])
        expected=(dict(layout='replicated',heads=[0,32]) if v41 else
                  dict(layout='q_gate_k_v',q=[0,16],kv=[0,2],columns=[8192,512,512]) if width==1 else
                  dict(layout='q_gate_k_v',q=[8*pos,8*pos+8],kv=[pos,pos+1],columns=[4096,256,256]))
        if width==1:
            from fault_injection.b3.service_catalogue import VOCAB_NAME, ORDER_NAME, NONFINITE_NAME, RANGE_NAME
            check(joined['development_only'] and all(row['sites'][k]==dict(
                reason='TP1_NO_VOCABULARY_GATHER',candidate_only=False)
                for k in (VOCAB_NAME,ORDER_NAME,NONFINITE_NAME,RANGE_NAME)), 'SINGLETON_GATHER')
        check(item['ownership']==expected,'OWNERSHIP')
        owners.append(expected)
    check(len(witnesses)==2*width, 'WITNESS_ID')
    return dict(port=port,profile=profile,api=joined['apis'],ep=joined['ep'],tp=joined['tp'],
                raw=digest(raw),run=joined['run'],projection=site,ownership=owners,
                methods=engine.log,sites_requested=len(names),projection_candidates=len(owners),
                workers_per_engine=width,engine_processes=2,worker_processes_individually_simulated=False,
                trial_permits=0,qualification_granted=False)


async def run():
    result=installation()
    core=sys.modules['vllm.v1.engine.core']=ModuleType('vllm.v1.engine.core')
    core.EngineCoreProc=type('BareEngine', (), {})
    mp=multiprocessing.get_context('spawn')
    processes=[]
    pipes=[]
    try:
        for e in (0,1):
            p,q=mp.Pipe()
            job=mp.Process(target=serve,args=(e,q))
            job.start()
            q.close()
            pipes.append(p)
            processes.append(job)
        folder=Path(tempfile.mkdtemp(dir=ROOT)).resolve()
        result['cases']=[await census(p,port,width,pipes,folder) for p,port,width in CASES]
    finally:
        for p in pipes:
            try:
                p.send(None)
            except (EOFError,BrokenPipeError,OSError):
                pass
            p.close()
        for job in processes:
            job.join(30)
        check(all(j.exitcode==0 for j in processes),'SHUTDOWN')
    result.update(cpu_only=True,devices_used=False,qualification_granted=False,product_control=False,
                  loaded_model=False,actual_routing_proven=False,metadata_1214=False,
                  fixture_sha256={k.name:digest(k) for k in ROOT.glob('*.py')})
    path=folder/'dp2.json'
    path.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n',encoding='utf8')
    print(path.name, folder.name, digest(path))


if __name__=='__main__':
    asyncio.run(run())
