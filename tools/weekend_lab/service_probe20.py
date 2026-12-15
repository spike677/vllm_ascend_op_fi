"""Validate an isolated installed service via the actual dcat binary and vLLM API."""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
import urllib.parse
import urllib.request

OUT = Path('/evidence')
BASE = os.environ['DCAT_B3_URL']
PORT = str(urllib.parse.urlsplit(BASE).port)
SAMPLE = json.loads(Path('/trial/prompts.json').read_bytes())
B8 = 'quant.batch_scale_crowding'
GAIN = 'quant.scale_overestimate'
ARGS = ['--model', '/model', '--served-model-name', 'acceptance', '--host', '127.0.0.1', '--port', PORT,
        '--tensor-parallel-size', '2', '--distributed-executor-backend', 'mp', '--dtype', 'bfloat16',
        '--quantization', 'ascend', '--enforce-eager', '--enable-prefix-caching', '--async-scheduling',
        '--enable-prompt-tokens-details', '--max-model-len', '8192', '--max-num-seqs', '8',
        '--max-num-batched-tokens', '8192', '--seed', '42', '--language-model-only',
        '--limit-mm-per-prompt', '{"image":0,"video":0}', '--gpu-memory-utilization', '0.8',
        '--trust-remote-code', '--worker-extension-cls', 'fault_injection.b3.service_worker.ServiceExtension']


V41 = os.environ['DCAT_SERVICE_PROFILE'] == 'v41-tp2-ep2'
if V41:
    ARGS = ['--model', '/model', '--served-model-name', 'micro41', '--host', '127.0.0.1', '--port', PORT,
            '--tensor-parallel-size', '2', '--enable-expert-parallel', '--distributed-executor-backend', 'mp',
            '--dtype', 'bfloat16', '--load-format', 'dummy', '--skip-tokenizer-init', '--quantization', 'ascend',
            '--language-model-only', '--enforce-eager', '--no-enable-prefix-caching', '--no-async-scheduling',
            '--block-size', '128', '--max-model-len', '2048', '--max-num-seqs', '1',
            '--max-num-batched-tokens', '2048', '--gpu-memory-utilization', '0.64', '--seed', '42',
            '--worker-extension-cls', 'fault_injection.b3.service_worker.ServiceExtension']


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(label, result):
    with (OUT/(label+'.json')).open('x') as w:
        json.dump(result, w, indent=2, sort_keys=True, ensure_ascii=False)
    print(label, flush=True)


def command(label, text, expected=0):
    argv = text if isinstance(text, list) else ['dcat', text]
    p = sp.run(argv, text=True, capture_output=True, timeout=220)
    save(label+'-command',dict(argv=argv,exit=p.returncode))
    (OUT/(label+'.log')).write_text(p.stdout+p.stderr)
    check(p.returncode == expected, label+' EXIT '+str(p.returncode)+' '+p.stdout[:170]+p.stderr[-160:])
    location, = [s[10:] for s in p.stdout.splitlines() if s.startswith('JSON_FILE=')]
    item = json.loads(Path(location).read_bytes())
    save(label, item)
    check(item['exit_code'] == expected, label)
    return item


def request_json(path, body):
    return urllib.request.Request(BASE+path, data=json.dumps(body).encode('utf-8'),
                                  headers={'Content-Type': 'application/json'}, method='POST')


def completion(prompts, n):
    body = dict(model='acceptance', prompt=prompts, temperature=0, seed=42, max_tokens=n,
                logprobs=5, return_token_ids=True, ignore_eos=True)
    if V41:
        body.update(model='micro41', prompt=prompts[0])
        body.pop('logprobs')
    return body


def infer(label, prompts, n=4):
    body = completion(prompts, n)
    t = time.monotonic()
    try:
        with urllib.request.urlopen(request_json('/v1/completions', body), timeout=600 if label in ('warm-up', 'base') else 180) as reply:
            raw = reply.read()
    except urllib.error.HTTPError as exc:
        (OUT/(label+'-http.txt')).write_bytes(exc.read())
        raise
    (OUT/(label+'.raw')).write_bytes(raw)
    answer = json.loads(raw)
    ordered = sorted(answer['choices'], key=lambda x: x['index'])
    check([x['index'] for x in ordered] == list(range(len(prompts))), label+' INDEX')
    cached = (answer['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')
    result = dict(tokens=[c.get('token_ids') or c['logprobs']['tokens'] for c in ordered],
                  cached=cached, duration=time.monotonic()-t, started=t, ended=time.monotonic(),
                  text=[c['text'] for c in ordered], prompts=prompts)
    save(label, result)
    check(all(len(row) == n for row in result['tokens']), label+' TOKENS')
    return result


def status():
    with urllib.request.urlopen(request_json('/b3/control', dict(action='status', payload={})), timeout=45) as r:
        return json.loads(r.read())


def cfe_catalogue():
    import configparser
    from dcatpfi_tools.b3_public_names import PUBLIC
    from dcatpfi_tools.records import section
    from fault_injection.b3.service_catalogue import CONTRACTS
    path = OUT/'candidate.cfe'
    result = sp.run(['dcatpfi-registry', 'export-cfe', '--output', str(path)], check=True, capture_output=True)
    assert json.loads(result.stdout)['recipes'] == len(CONTRACTS)
    config = configparser.ConfigParser(interpolation=None, strict=True)
    config.read(path, encoding='utf8')
    routes = {}
    for public, meta in PUBLIC.items():
        internal = meta['internal_name']
        if internal not in CONTRACTS:
            continue
        sec = config[section(public)]
        check(sec['mechanism'] == public and set(sec)=={'+','?','-','mechanism'}, 'CFE_BINDING')
        routes[public] = {}
        for opcode,verb in (('+','enable'),('?','status'),('-','disable')):
            check(sec[opcode].split() == ['dcatpfi-registry',verb,'#mechanism#'], 'CFE_TEMPLATE')
            routes[public][verb] = ['dcatpfi-registry',verb,sec['mechanism']]
    check(len(config.sections()) == len(routes) == len(CONTRACTS), 'CFE_COUNT')
    return routes


def launch():
    if sys.argv[1] == '--imports':
        from dcatpfi_tools.service_api import arguments, attach
        from dcatpfi_tools.service_engine import install
        from dcatpfi_tools.service_control import software
        from vllm.engine.arg_utils import AsyncEngineArgs
        install()
        sys.argv = ['service'] + ARGS
        api, args = arguments()
        attach(api)
        app = api.build_app(args, ('generate',), None)
        from starlette.routing import Match
        for path in ('/b3/control','/v1/completions'):
            scope = dict(type='http', path=path, method='POST', root_path='', app=app)
            request = request_json(path, dict(model='acceptance'))
            check(request.get_header('Content-type') == 'application/json' and
                  request.get_method() == 'POST' and json.loads(request.data)['model'] == 'acceptance',
                  'REQUEST_JSON')
            check(any(r.matches(scope)[0] == Match.FULL for r in app.routes), 'API_ROUTE:'+path)
        parsed = AsyncEngineArgs.from_cli_args(args)
        check(parsed.model == '/model' and parsed.enforce_eager and parsed.max_num_seqs == (1 if V41 else 8)
              and parsed.async_scheduling == (not V41) and parsed.enable_prefix_caching == (not V41), 'API_ARGS')
        check(shutil.which('dcat'), 'DCAT')
        sp.run(['dcat', '--help'], check=True)
        check(shutil.which('dcatpfi-service') and shutil.which('dcatpfi-registry'),'ENTRY')
        cfe_catalogue()
        import service_executor20
        import service_window_controller
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest
        samples = [[list(range(30,94))]] if V41 else [SAMPLE['prompt'][:n] for n in (1,2,3,8)]
        for sample in samples:
            parsed_body = CompletionRequest.model_validate(completion(sample, 1 if V41 else 4))
            check(parsed_body.return_token_ids and parsed_body.prompt == (sample[0] if V41 else sample),
                  'REQUEST_PROTOCOL')
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageWitness
        save('precheck', dict(software=software(), args=ARGS, qualification_granted=False, devices_used=False))
        return
if __name__ == '__main__':
    launch()
