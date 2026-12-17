"""Offline comparison of the installed cache gate using reviewed scheduler methods.

Run with python -I -B -S and a directory that contains installed/, one wheel,
and a folder per stack with the files below. Only fixtures enter this test.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
import zipfile


MANAGER = 'vllm/v1/core/encoder_cache_manager.py'
SCHEDULER = 'vllm/v1/core/sched/scheduler.py'
Q_RUNNER = 'vllm/v1/worker/gpu/model_runner.py'
Q_INPUT = 'vllm/v1/worker/gpu/mm/encoder_cache.py'
V_GPU = 'vllm/v1/worker/gpu_model_runner.py'
V_NPU = 'vllm_ascend/worker/v1/model_runner.py'
PINS = {
    'q4': {
        MANAGER: 'b4fec408059ab6d8ca19ccc8f93fe33ce599ec76e1cde50b836af4518cf2b634',
        SCHEDULER: '0f75e0e91ea22af8a79e80af4d187630c043509bdcd7b18098f4ec10e6b10c47',
        Q_INPUT: '191e1f5e33a066b0692ed132774c37a99108477a7ac25f3addc47efe763c1c9a',
        Q_RUNNER: '50b8ca4107a579fcf9a889c55325624ea7a5c9c120b0bb9f85e37941a854bc72',
    },
    'v41': {
        MANAGER: '7ac571f00af4fb2ac7f0ef1206ca5c380043676adefd0cff242dd7142806dbc3',
        SCHEDULER: 'd9a39870286c424cef2fc0730e24092ee3df67e848608e2278944846bab804ae',
        V_GPU: '4cf95efe4ea8caa3110dcd231ff95ceb97e8136f5056e6bdd388300a484c4a81',
        V_NPU: '9a7092b0a88a40692c6e4f7bae31dace61a01de7213ae94af909e597bdaa5ea6',
    }
}


def reviewed_classes(stack, model):
    env = dict(OrderedDict=OrderedDict)
    proof = {}

    def load(name, path, members, base=None):
        raw = (stack/path).read_bytes()
        assert sha256(raw).hexdigest() == PINS[model][path]
        node, = [n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == name]
        methods = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in members]
        assert len(methods) == len(members) and all(not n.decorator_list for n in methods)
        proof[name] = {n.name: [n.lineno, n.end_lineno] for n in methods}
        node.body = methods
        node.bases = [] if not base else [ast.Name(id=base, ctx=ast.Load())]
        node.decorator_list = []
        node.keywords = []
        tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        exec(compile(tree, path, 'exec'), env)

    fields = ['__init__', 'allocate', 'free_encoder_input', 'free', 'get_cached_input_ids',
              'check_and_update_cache', 'reset']
    if model == 'q4':
        fields.append('_add_cached_input_id')
    load('EncoderCacheManager', MANAGER, fields)
    load('Scheduler', SCHEDULER, ['get_request_counts'])
    if model == 'q4':
        load('EncoderCache', Q_INPUT, ['__init__', 'add_request', 'remove_request', 'reset_encoder_cache'])
        load('GPUModelRunner', Q_RUNNER, ['finish_requests', '_remove_request'])
    else:
        load('GPUModelRunner', V_GPU, ['reset_encoder_cache'])
        load('NPUModelRunner', V_NPU, ['reset_encoder_cache', '_get_encoder_output_from_cache'], 'GPUModelRunner')
    return NS(**env), proof


def refused(fn, code):
    try:
        fn()
    except ValueError as error:
        assert str(error) == 'PATCH_CACHE_' + code, error
        return code
    raise AssertionError('unexpected acceptance: ' + code)


def replay(stack, model, gate, legacy):
    fw, methods = reviewed_classes(stack, model)
    sched = fw.Scheduler()
    sched.running, sched.waiting, sched.kv_holding_waiting, sched.async_kv_waiting = [], [], [], []
    sched.has_unfinished_requests = lambda: False
    sched.requests, sched.ec_connector = {}, None
    manager = sched.encoder_cache_manager = fw.EncoderCacheManager(64)
    core = NS(scheduler=sched, is_scheduler_paused=lambda: True, has_work=lambda: False,
              batch_queue=[], reset_encoder_cache=lambda: None)

    def state():
        with patch.dict(sys.modules, {'vllm.v1.core.encoder_cache_manager': fw}):
            return gate.scheduled(core)

    def request(identity, images='X'):
        return NS(request_id=identity, get_num_encoder_embeds=lambda _: 4,
                  mm_features=[NS(identifier=key) for key in images])

    def rows():
        return [dict(rank=3, ok=True, encoder=gate.worker(runner, model))]

    def drained():
        gate.verify_drained(state(), rows(), [3], model)

    def empty():
        gate.verify_empty(state(), rows(), [3], model)

    queues = {}
    if not legacy:
        for name in ['running', 'waiting', 'kv_holding_waiting'] + (['async_kv_waiting'] if model=='q4' else []):
            getattr(sched, name).append('work')
            queues[name] = refused(state, 'IN_FLIGHT')
            getattr(sched, name).clear()

    if model == 'q4':
        runner = fw.GPUModelRunner()
        cache = runner.encoder_cache = fw.EncoderCache()
        runner.reset_encoder_cache = cache.reset_encoder_cache
        runner.model_state = runner.lora_state = NS(remove_request=lambda _: None)
        runner.draft_tokens_handler = set()
        runner.pooling_runner = runner.speculator = runner.pp_handler = runner.prompt_logprobs_worker = None
        runner.req_states = NS(remove_request=lambda _: 0)
    else:
        runner = fw.NPUModelRunner()
        runner.encoder_cache, runner.tmp_encoder_cache, runner.cpu_encoder_cache, runner.cached = {}, {}, {}, {}
        runner._pending_encoder_cache_copies = []
        calls = []
        runner._sync_device = lambda: calls.append('sync')
        runner.late_interaction_runner = NS(clear=lambda: calls.append('base_reset'))

    first, second = request('first', 'XX'), request('second')
    assert not manager.check_and_update_cache(first, 0)
    manager.allocate(first, 0)
    assert manager.check_and_update_cache(first, 1)
    assert manager.check_and_update_cache(second, 0)
    readers = []

    def observe():
        readers.append(len(manager.cached['X']))
        if legacy:
            return
        assert state()['counts']['reader_links'] == readers[-1]
        if readers[-1]:
            refused(drained, 'SCHEDULER_READERS')
        else:
            drained()
            refused(empty, 'SCHEDULER_STALE')

    observe()
    manager.free_encoder_input(first, 0)
    observe()
    manager.free(first)
    observe()
    manager.free(second)
    observe()
    assert readers == [2, 2, 1, 0]
    assert manager.check_and_update_cache(request('third'), 0)
    manager.free(request('third'))
    manager.reset()
    assert not manager.check_and_update_cache(request('fourth'), 0)
    record = dict(methods=methods, sources=PINS[model], readers=readers, queues=queues,
                  reuse_after_free=True, reuse_after_reset=False)
    if model == 'q4':
        results = []
        for preempted, slot in ((False,0), (True,0), (False,None)):
            runner.req_states = NS(remove_request=lambda _: slot)
            key = 'fourth'
            cache.add_request(key, request(key).mm_features)
            cache.encoder_outputs['X'] = 'reusable'
            if not legacy:
                refused(drained, 'REQUEST_INPUTS')
            # This intentionally replayed framework reset is the historical
            # counterexample, never a request to the service controller.
            runner.reset_encoder_cache()
            before = rows()[0]['encoder']
            assert before == dict(caches={'encoder_outputs':0}, request_inputs=1)
            if legacy:
                empty()
            else:
                refused(empty, 'REQUEST_INPUTS')
            finish = NS(finished_req_ids=set() if preempted else {key},
                        preempted_req_ids={key} if preempted else set())
            runner.finish_requests(finish)
            after = rows()[0]['encoder']
            assert after['request_inputs'] == int(slot is None)
            if slot is None and not legacy:
                refused(empty, 'REQUEST_INPUTS')
            else:
                empty()
            results.append(dict(preempted=preempted, owner_slot=slot, before=before, after=after,
                                accepted_before=legacy, accepted_after=legacy or slot is not None))
        record['finish'] = results
    else:
        runner.cpu_encoder_cache['X'] = 'host'
        runner.cached['X'] = {'first'}
        runner._pending_encoder_cache_copies.append('copy')
        runner._copy_cpu_encoder_cache_to_device = lambda value, **kw: value
        runner.use_score_encoder_cache = False
        assert runner._get_encoder_output_from_cache('X') is None
        if not legacy:
            drained()
        refused(empty, 'WORKER_STALE')
        runner.reset_encoder_cache()
        assert calls == ['sync','base_reset'] and runner._get_encoder_output_from_cache('X') is None
        empty()
        record.update(after=rows()[0]['encoder'], reset_events=calls, score_cache_enabled=False)
    return record


if __name__ == '__main__':
    assert sys.flags.isolated and not sys.flags.optimize
    root = Path(sys.argv[1]).resolve()
    variant = sys.argv[2]
    assert variant in ('dev49', 'dev50')
    dist = root/variant
    wheel, = dist.glob('*.whl')
    sys.path.insert(0, str(dist/'installed'))
    from fault_injection.b3 import service_visual_cache as gate

    installed = Path(gate.__file__).resolve().relative_to(dist/'installed')
    with zipfile.ZipFile(wheel) as archive:
        source = archive.read(installed.as_posix())
        assert source == (dist/'installed'/installed).read_bytes()
    assert hasattr(gate, 'verify_drained') == (variant == 'dev50')
    stacks = {k:replay(root/k, 'q4' if k.startswith('q') else 'v41', gate, variant=='dev49')
              for k in ('q2','q3','v2','v3')}
    print(json.dumps(dict(stacks=stacks, wheel=sha256(wheel.read_bytes()).hexdigest(),
                          cache_module=sha256(source).hexdigest(), devices_used=False,
                          activated=False, qualification_granted=False), sort_keys=True))
