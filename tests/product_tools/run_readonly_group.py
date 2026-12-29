"""CPU-only isolated installed-wheel regression for native read-only discovery.

Copy this file and the existing installed_tp8_21 fixtures to a separate folder
beside installed/ as documented. This driver has no engine control operations.
"""
import asyncio
from hashlib import sha256
from importlib import metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile


def require(condition, name):
    if not condition:
        raise ValueError(name)


ROOT = Path(__file__).resolve().parent
require(sys.flags.isolated and 'PYTHONPATH' not in os.environ, 'ISOLATION')
require((ROOT/'installed').is_dir() and not any(k.startswith('DCAT_SERVICE_') for k in os.environ),
        'WORKSPACE')
sys.path.insert(0, str(ROOT))
import installed_tp8_21 as fixture
from dcatpfi_tools.service_discovery import ReadOnlyWorker, snapshot
from dcatpfi_tools.service_control import Controller
from fault_injection.b3.service_worker import RECIPES

NAME = fixture.NAME
MEMBERS = fixture.GROUP


def check_install():
    wheel, = ROOT.glob('*.whl')
    token = sha256(wheel.read_bytes()).hexdigest()
    require(fixture.FULL and fixture.REFERENCE['reference_wheel'] == token, 'REFERENCE')
    with ZipFile(wheel) as z:
        files = [n for n in z.namelist() if n.endswith('.py')]
        require(all(z.read(n) == (ROOT/'installed'/n).read_bytes() for n in files), 'FILE')
    for name in ('dcatpfi_tools.service_discovery','dcatpfi_tools.service_control',
                 'fault_injection.b3.service_worker'):
        require(Path(sys.modules[name].__file__).resolve().is_relative_to(ROOT/'installed'), 'MIXED')
    return token, len(files)


def child(rank, pipe):
    fixture.torch.set_num_threads(1)
    check_install()
    os.environ['VLLM_PLUGINS'] = 'ascend'
    module = sys.modules['vllm.v1.engine.core'] = ModuleType('vllm.v1.engine.core')
    module.EngineCoreProc = type('FixtureCore', (), {})
    real_version = metadata.version

    def version(name):
        return 'CPU-standin' if name in ('torch-npu','vllm','vllm-ascend') else real_version(name)

    worker = None
    while True:
        try:
            task = pipe.recv()
        except EOFError:
            return
        if task is None:
            return
        try:
            stage, payload, model, fault = task
            v41 = model == 'v41'
            special = rank == MEMBERS[1]
            if stage == 'identity':
                os.environ['DCAT_SERVICE_PROFILE'] = model
                inst, target = fixture.build(rank, MEMBERS, v41)
                worker = ReadOnlyWorker()
                worker.rank, worker.model_runner = rank, inst.model_runner
                if fault == 'geometry' and special:
                    target.weight_scale = fixture.torch.nn.Parameter(
                        target.weight_scale.new_ones(1), requires_grad=False)
                if fault == 'moved_source' and special:
                    cfg = worker.model_runner.vllm_config.model_config.hf_text_config
                    cfg.index_source_layer_ids = cfg.index_source_layer_ids[1:]
            require(stage in ('identity','resolve','status'), 'OPERATION')
            with patch.object(metadata, 'version', version):
                answer = worker.dcat_service(stage, payload)
            pipe.send((None, answer))
        except Exception as error:
            pipe.send((type(error).__name__ + ':' + str(error)[:180], None))


class Workers:
    def __init__(self):
        self.jobs, self.pipes = [], []
        self.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=len(MEMBERS)))
        ctx = mp.get_context('spawn')
        for rank in MEMBERS:
            parent, local = ctx.Pipe()
            job = ctx.Process(target=child, args=(rank,local))
            job.start()
            local.close()
            self.jobs.append(job)
            self.pipes.append(parent)

    def close(self):
        for p in self.pipes:
            if not p.closed:
                try:
                    p.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
                p.close()
        for job in self.jobs:
            job.join(30)
        require(all(j.exitcode == 0 for j in self.jobs), 'SHUTDOWN')

    async def collective_rpc(self, method, args, timeout):
        require(method == 'dcat_service', 'RPC')
        stage, data = args
        require(stage in ('identity','resolve','status'), 'UNEXPECTED_STAGE')
        for p in self.pipes:
            p.send((stage, data, self.model, self.fault))
        replies = []
        for p in self.pipes:
            require(p.poll(timeout), 'NO_RESPONSE')
            err, value = p.recv()
            require(err is None, str(err))
            replies.append(value)
        if self.fault == 'missing' and stage == 'status':
            replies.pop()
        if self.fault == 'different_ep_order' and stage == 'identity':
            replies[-1]['identity']['ep'].reverse()
        if self.fault == 'boot_drift' and stage == 'resolve':
            replies[0]['boot'] = 'restarted'
        if self.fault == 'pins' and stage == 'status':
            replies[-1]['report']['pins'] = 1
        return replies[::-1]


def verify(report, model):
    require(list(report['members']) == MEMBERS and not report['bindings'] and
            not report['plugin'] and not report['qualification_granted'] and
            not report['calls_observed'], 'SCOPE')
    v41 = model == 'v41'
    require(len({r['pid'] for r in report['identity']}) == len(MEMBERS), 'PROCESSES')
    sites = [row['sites'][NAME] for row in report['sites']]
    layer = fixture.REFERENCE['first'] if v41 else 3
    site = f'language_model.model.layers.{layer}.self_attn.' + ('indexer.wq_b' if v41 else 'qkv_proj')
    for index, item in enumerate(sites):
        require(item.get('site') == site and item.get('witness')
                and item.get('reason') == 'ValueError SERVICE_READ_ONLY', 'SITE_OR_SCOPE')
        owner = item['ownership']
        if v41:
            require(owner == {'layout':'replicated','heads':[0,32]} and
                    item['replica'] == sites[0]['replica'], 'INDEX_REPLICA')
        else:
            require(owner['columns'] == [1024,256,256] and owner['q'] == [index*2,index*2+2]
                    and owner['kv'] == [index//4,index//4+1], 'QKV_SHARD')
    return dict(site=site, tp=MEMBERS, ep=report['identity'][0]['ep'],
                returned_per_rank=len(report['sites'][0]['sites']),
                ownership=[r['ownership'] for r in sites], idle=True, trials=0)


async def exercise(pool, model):
    pool.model = model
    cases = dict(missing='B3_CONTROL_RANK_SET', boot_drift='SERVICE_BOOT_DRIFT',
                 pins='READ_ONLY_GROUP_OR_ACTIVE',
                 geometry='ValueError D032_INDEX_LAYOUT' if model == 'v41' else 'ValueError D032_SEGMENTS')
    if model == 'v41':
        cases.update(different_ep_order='SERVICE_PROFILE_DRIFT:ep', moved_source='SERVICE_RUNTIME_DRIFT:runtime')
    pool.fault = None
    controller = Controller(pool)
    await controller.start()
    first = await snapshot(controller, list(RECIPES))
    proof = verify(first,model)
    second = await snapshot(controller, list(RECIPES))
    require(first == second, 'REPEAT')
    failures = {}
    for fault in cases:
        pool.fault = fault
        c = Controller(pool)
        try:
            await c.start()
            data = await snapshot(c, [NAME])
            if fault == 'geometry':
                reasons = [entry['sites'][NAME]['reason'] for entry in data['sites']]
                target = ['ValueError SERVICE_READ_ONLY'] * len(MEMBERS)
                target[1] = cases[fault]
                require(reasons == target, 'UNEXPECTED_REASONS:' + str(reasons))
                failures[fault] = reasons[1]
                continue
            verify(data,model)
        except (RuntimeError, ValueError) as e:
            if str(e) != cases[fault] or fault == 'geometry':
                raise
            failures[fault] = str(e)
        else:
            raise ValueError('UNDETECTED_' + fault)
    pool.fault = None
    c = Controller(pool)
    await c.start()
    require(set(c.boots.values()).isdisjoint(controller.boots.values()), 'OLD_BOOT')
    require(verify(await snapshot(c,list(RECIPES)),model) == proof, 'FRESH')
    return dict(proof, negatives=failures, repeated=True, fresh_identity=True)


def main():
    wheel, count = check_install()
    pool = Workers()
    try:
        results = {m:asyncio.run(exercise(pool,m)) for m in ('q4','v41')}
    finally:
        pool.close()
    proof = dict(wheel=wheel, installed_python=count, process_count=len(pool.jobs),
                 tests=results, plugin=False, control=False, devices_used=False, model_loaded=False,
                 qualification_granted=False, metadata=fixture.REFERENCE,
                 fixtures={p.name:sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},
                 scope='Projection only. CPU fixtures for model, tensors, runtime, group and software versions. '
                       'No traffic, no trial grant, no inference, no A3 result.')
    (ROOT/'readonly.json').write_text(json.dumps(proof,sort_keys=True,indent=2)+'\n',
                                      encoding='utf-8',newline='\n')


if __name__=='__main__':
    main()
