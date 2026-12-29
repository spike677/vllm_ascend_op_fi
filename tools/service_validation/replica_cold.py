"""Read-only Qwen4 DP2/TP1 cold start. Native server, no controller or plugin."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import visual_discovery as trial
import visual_cases as cases

require = cases.require
OUT = trial.OUT
EP = os.environ.get('DCAT_DISCOVERY_EP')
OBSERVER = 'dcatpfi_tools.service_ep_observer.ObserverWorker'
CODES = EP == 'q4-ep-code-preflight'
SCALES = EP == 'q4-ep-scale-preflight'
if CODES:
    OBSERVER = 'dcatpfi_tools.service_ep_code_preflight.CodeWorker'
elif SCALES:
    OBSERVER = 'dcatpfi_tools.service_ep_scale_preflight.ScaleWorker'
COMMAND = ['vllm', 'serve', '/model', '--served-model-name', 'acceptance', '--host', '127.0.0.1',
           '--port', '19729', '--tensor-parallel-size', '1', '--data-parallel-size', '2',
           '--data-parallel-size-local', '2', '--enable-expert-parallel',
           '--distributed-executor-backend', 'mp', '--dtype', 'bfloat16', '--quantization', 'ascend',
           '--enforce-eager', '--enable-prefix-caching', '--async-scheduling',
           '--enable-prompt-tokens-details', '--max-model-len', '8192', '--max-num-seqs', '8',
           '--max-num-batched-tokens', '8192', '--seed', '42', '--limit-mm-per-prompt',
           '{"image":1,"video":0}', '--gpu-memory-utilization', '0.8', '--trust-remote-code',
           '--shutdown-timeout', '40',  # one common budget for frontends, cores and coordinator
           '--worker-extension-cls', OBSERVER if EP else trial.WORKER, '--middleware', trial.MIDDLEWARE]


if SCALES or CODES:
    COMMAND[-4:-4] = ['--api-server-count','1']


def check_env():
    from dcatpfi_tools.service_discovery import environment
    environment(os.environ)
    require(EP in (None,'q4-dp2-tp1-ep2','q4-ep-scale-preflight','q4-ep-code-preflight')
            and CODES==Path('/trial/ep-codes').is_file()
            and SCALES==Path('/trial/ep-scales').is_file()
            and (EP=='q4-dp2-tp1-ep2')==Path('/trial/ep-observation').is_file(),
            'EP_SETTING')
    require(os.environ.get('DCAT_DISCOVERY_DIR') == str(OUT)
            and os.environ.get('DCAT_SERVICE_PROFILE') == 'q4'
            and os.environ.get('DCAT_DISCOVERY_SCOPE') == 'catalogue'
            and os.environ.get('DCAT_DISCOVERY_FINAL') == 'before_stop'
            and not os.path.lexists('/tmp/dcatpfi/control.sock'), 'ISOLATION')


def child_env():
    env = os.environ.copy()
    # Leave room for both engine shutdown and the coordinator inside 40 s.
    if EP:
        env.setdefault('VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS','22')
        require(env['VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS']=='22','WORKER_EXIT_BUDGET')
    return env


def precheck():
    from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from dcatpfi_tools import service_discovery as discovery
    from fault_injection.b3.service_worker import software
    require(not list(Path('/dev').glob('davinci*')), 'PREFLIGHT_DEVICE')
    parser = FlexibleArgumentParser()
    cli = ServeSubcommand()
    cli.subparser_init(parser.add_subparsers())
    args = parser.parse_args(COMMAND[1:])
    cli.validate(args)
    args.model = args.model_tag
    cfg = AsyncEngineArgs.from_cli_args(args)
    discovery.validate(args)
    discovery.unarmed()
    if CODES:
        from dcatpfi_tools.service_ep_code_preflight import MODE, CodeWorker, reconcile
        from fault_injection.b3.service_expert_domain import inspect_owner
        require(MODE==EP and callable(CodeWorker.dcat_service) and callable(reconcile)
                and callable(inspect_owner) and args.api_server_count==1, 'EP_CODE_TOOL')
    elif SCALES:
        from dcatpfi_tools.service_ep_scale_preflight import MODE, ScaleWorker, reconcile
        from fault_injection.b3.service_expert_domain import inspect_owner
        require(MODE==EP and callable(ScaleWorker.dcat_service) and callable(reconcile)
                and callable(inspect_owner) and args.api_server_count==1, 'EP_SCALE_TOOL')
    elif EP:
        from dcatpfi_tools.service_ep_observer import Calls
        require(Calls(None,None).monitor is not None, 'EP_MONITOR')
    require(cfg.enable_expert_parallel and cfg.enforce_eager and cfg.enable_prefix_caching
            and cfg.async_scheduling and cfg.shutdown_timeout == 40 and cfg.tensor_parallel_size == 1 and cfg.max_num_seqs == 8
            and cfg.data_parallel_size == cfg.data_parallel_size_local == 2 and cfg.model == '/model'
            and not cfg.language_model_only and not cfg.skip_tokenizer_init, 'CONFIG')
    cases.verify(ChatCompletionRequest)
    trial.save('precheck', dict(software=software(), argv=COMMAND, devices_used=False,
                                worker_timeout=child_env().get('VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS'),
                                images=[x['sha256'] for x in cases.images()], plugin=False,
                                discovery=True, trial=False, control=False, qualification_granted=False))


def wait_views(process, run, start=None):
    from dcatpfi_tools.service_replicas import merge_views
    phase = 'startup' if start is None else 'final'
    end = time.monotonic() + 85
    while time.monotonic() < end:
        require(process.poll() is None, 'DISCOVERY_EXIT')
        files = sorted(OUT.glob(run + '-api-*/discovery-' + phase + '.json'))
        if files:
            try:
                rows = [json.loads(p.read_bytes()) for p in files]
            except json.JSONDecodeError:
                time.sleep(.2)
                continue
            require(all('error' not in r for r in rows), 'DISCOVERY_' + phase)
            front = rows[0]['frontend']
            if len(rows) == front['api_count']:
                merged = merge_views(rows, startup=start)
                require(merged['run'] == run and merged['lb'] == 'internal'
                        and merged['width'] == 1 and merged['profile'] == 'q4'
                        and merged['development_only'] and not merged['control_enabled']
                        and len(merged['boots']) == len(merged['ep']) == 2, 'LIVE_LAYOUT')
                if CODES or SCALES:
                    if CODES:
                        from dcatpfi_tools.service_ep_code_preflight import reconcile
                    else:
                        from dcatpfi_tools.service_ep_scale_preflight import reconcile
                    single, = rows
                    proof = reconcile(merged,single,startup=start[0] if start else None)
                    trial.save('numerical-'+phase,proof)
                elif EP:
                    groups=[[r['ep_observation'] for r in api['status']] for api in rows]
                    require(len(groups)==2 and len(groups[0])==2 and groups[0]==groups[1]
                            and all(s['finished']==(phase=='final') for s in groups[0]),'OBSERVER_PHASE')
                trial.save('merged-' + phase, merged)
                return rows
        time.sleep(.25)
    raise TimeoutError('DISCOVERY_' + phase)


def metrics(label):
    # The service's normal Prometheus output can distinguish source engines.
    # Never infer a remote contribution solely from API overlap or counters.
    try:
        with urllib.request.urlopen(trial.BASE+'/metrics', timeout=10) as r:
            text = r.read(4*1024*1024).decode()
        lines = [s for s in text.splitlines() if s.startswith('vllm:') and
                 any(x in s for x in ('request_success','num_requests','prompt_tokens_total',
                     'generation_tokens_total','kv_cache_usage','prefix_cache','mm_cache'))]
        trial.save(label, dict(lines=lines))
    except (OSError, ValueError) as exc:
        trial.save(label + '-unavailable', dict(reason=type(exc).__name__))


def run():
    from dcatpfi_tools.service_discovery import final_request
    run = os.urandom(16).hex()
    os.environ['DCAT_DISCOVERY_RUN_ID'] = run
    env = child_env()
    trial.save('starting', dict(run=run, argv=COMMAND, control=False, qualification_granted=False,
                                worker_timeout=env.get('VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS')))
    start = time.monotonic()
    proc = subprocess.Popen(COMMAND, env=env)
    reason = 'startup'
    snapshots = None
    try:
        while time.monotonic() - start < 1580:
            require(proc.poll() is None, 'SERVICE_EXIT')
            try:
                with urllib.request.urlopen(trial.BASE+'/health', timeout=5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(2)
        else:
            raise TimeoutError('STARTUP')
        reason = 'startup_identity'
        snapshots = wait_views(proc, run)
        check_env()
        metrics('metrics-start')
        reason = 'inference'
        waves = []
        for k, indices in enumerate([*cases.cases(False), cases.cases(False)[-1]]):
            require(proc.poll() is None and time.monotonic() - start < 2770, 'WINDOW')
            waves.append(cases.run(trial, 'image-wave-' + str(k), indices, 4))
            time.sleep(1.2)
            metrics('metrics-' + str(k))
        require(waves[-1]['prompts'] == waves[-2]['prompts'], 'REPEAT')
        reason = 'before_stop'
        check_env()
    finally:
        try:
            if snapshots and proc.poll() is None:
                for r in snapshots:
                    folder = OUT/(run + '-api-' + str(r['frontend']['api_index']))
                    final_request(folder).touch(exist_ok=False)
                wait_views(proc, run, snapshots)
                if reason == 'before_stop':
                    trial.save('completed', dict(argv=COMMAND, run=run, final='before_stop', discovery=True,
                        waves=[len(w['tokens']) for w in waves], repeat_tokens_equal=waves[-2]['tokens']==waves[-1]['tokens'],
                        trial=False, control=False, plugin=False, qualification_granted=False))
                    reason = 'completed'
            elif reason == 'before_stop':
                raise RuntimeError('EARLY_STOP')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(100)
            trial.save('release', dict(reason=reason, exit=proc.returncode, elapsed=time.monotonic()-start,
                       removed=not os.path.lexists('/tmp/dcatpfi/control.sock')))


if __name__ == '__main__':
    check_env()
    from replica_resources import attest
    trial.save('shared-memory', attest(os.statvfs('/dev/shm')))
    require(sys.argv[1:] in (['--imports'], ['--offline']), 'MODE')
    precheck() if sys.argv[1] == '--imports' else run()
