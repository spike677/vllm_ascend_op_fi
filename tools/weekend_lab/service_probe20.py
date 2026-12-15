"""Validate an isolated installed service via the actual dcat binary and vLLM API."""
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
import urllib.request

OUT = Path('/evidence')
BASE = os.environ['DCAT_B3_URL']
SAMPLE = json.loads(Path('/trial/prompts.json').read_bytes())
B8 = 'quant.batch_scale_crowding'
GAIN = 'quant.scale_overestimate'
ARGS = ['--model', '/model', '--served-model-name', 'acceptance', '--host', '127.0.0.1', '--port', '19729',
        '--tensor-parallel-size', '2', '--distributed-executor-backend', 'mp', '--dtype', 'bfloat16',
        '--quantization', 'ascend', '--enforce-eager', '--enable-prefix-caching', '--async-scheduling',
        '--enable-prompt-tokens-details', '--max-model-len', '8192', '--max-num-seqs', '8',
        '--max-num-batched-tokens', '8192', '--seed', '42', '--language-model-only',
        '--limit-mm-per-prompt', '{"image":0,"video":0}', '--gpu-memory-utilization', '0.8',
        '--trust-remote-code', '--worker-extension-cls', 'fault_injection.b3.service_worker.ServiceExtension']


V41 = os.environ['DCAT_SERVICE_PROFILE'] == 'v41-tp2-ep2'
if V41:
    ARGS = ['--model', '/model', '--served-model-name', 'micro41', '--host', '127.0.0.1', '--port', '19729',
            '--tensor-parallel-size', '2', '--enable-expert-parallel', '--distributed-executor-backend', 'mp',
            '--dtype', 'bfloat16', '--load-format', 'dummy', '--skip-tokenizer-init', '--quantization', 'ascend',
            '--language-model-only', '--enforce-eager', '--no-enable-prefix-caching', '--no-async-scheduling',
            '--block-size', '128', '--max-model-len', '2048', '--max-num-seqs', '1',
            '--max-num-batched-tokens', '2048', '--gpu-memory-utilization', '0.64', '--seed', '42',
            '--worker-extension-cls', 'fault_injection.b3.service_worker.ServiceExtension']


def micro():
    listed = command('catalogue', 'list fault')
    command('show', 'show '+GAIN)
    for r in listed['identity']:
        check(not r['async_scheduling'] and not r['prefix'] and r['capacity'] == 1 and
              listed['sites']['b3.row10.scale_overestimate']['site'].endswith('layers.1.self_attn.indexer.wq_b'), 'MICRO_PROFILE')
    prompts = [list(range(30,94))]
    normal = infer('base', prompts, 1)
    command('before', 'query')
    for k in ('first', 'again'):
        command(k+'-open', 'inject '+GAIN)
        try:
            infer(k+'-a', prompts, 1)
            one = command(k+'-one', 'query '+GAIN)
            infer(k+'-b', prompts, 1)
            two = command(k+'-two', 'query '+GAIN)
        finally:
            closed = command(k+'-close', 'clean '+GAIN)
        recovered = infer(k+'-off', prompts, 1)
        end = command(k+'-idle', 'query')
        for i in range(2):
            a, b = [x['ranks'][i]['value']['report'] for x in (one,two)]
            check(b['attempts']['hits'] > a['attempts']['hits'] > 0 and not b['first_failure']
                  and not b['missing'] and not b['rejected'], 'D032_CONSUMER')
            check(closed['ranks'][i]['idle_audit'] and end['ranks'][i]['value']['report']['idle'],
                  'D032_NOT_IDLE')
        check(normal['tokens'] == recovered['tokens'], 'D032_MICRO_RESTORE')
    save('completed', dict(qualification_granted=False, model='micro41', weights='dummy', cycles=2))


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


def infer(label, prompts, n=4):
    body = dict(model='acceptance', prompt=prompts, temperature=0, seed=42, max_tokens=n,
                logprobs=5, return_token_ids=True, ignore_eos=True)
    if V41:
        body.update(model='micro41', prompt=prompts[0])
        body.pop('logprobs')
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


def load_switch(label, action, name):
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        active = pool.submit(infer, label+'-request', SAMPLE['prompt'][:1], 48)
        while not active.done():
            row = status()
            if row.get('inflight'):
                save(label+'-inflight', row)
                break
            time.sleep(.015)
        transition = command(label, action+' '+name)
        active.result()
    return transition


def main():
    started = time.monotonic()
    initial = command('catalogue', 'list fault')
    for r in initial['identity']:
        check(r['async_scheduling'] and r['prefix'] and r['capacity'] == 8, 'CONFIG')
    command('show', 'show '+B8)
    prompts = SAMPLE['prompt']
    prefix = 'The archive contains a blue notebook and a red pencil. '*148
    other = 'The archive contains a white notebook and a black pencil. '*148
    base = infer('base', prompts)
    a = infer('cold', [prefix+prompts[0]])
    b = infer('warm', [prefix+prompts[1]])
    c = infer('different', [other+prompts[1]])
    command('before', 'query')
    opened = load_switch('open', 'inject', B8)
    command('repeat', 'inject '+B8, 4)
    probs = {}
    try:
        single = infer('one', [prefix+prompts[0]])
        repeated = infer('reuse', [prefix+prompts[1]])
        alt = infer('fresh', [other+prompts[1]])
        command('single-query', 'query '+B8)
        infer('pair', [prompts[0], prompts[1]])
        infer('mixed', [prefix+prompts[3], prompts[5]])
        infer('eight', prompts)
        first = command('first', 'query '+B8)
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            for size in (1, 2, 8):
                jobs = [pool.submit(infer, f'parallel-{size}-{i}',
                                    [prompts[i] if i%2 == 0 else prefix+prompts[i]]) for i in range(size)]
                for job in jobs:
                    job.result()
        second = command('second', 'query '+B8)
    finally:
        closed = load_switch('close', 'clean', B8)
    restored = infer('off', prompts)
    off_a = infer('off-cold', [prefix+prompts[0]])
    off_b = infer('off-warm', [prefix+prompts[1]])
    off_c = infer('off-other', [other+prompts[1]])
    command('idle', 'query')
    for i, name in enumerate((B8, GAIN)):
        key = 'again'+str(i)
        command(key+'-open', 'inject '+name)
        try:
            infer(key+'-a', prompts)
            infer(key+'-b', prompts[:2])
            probs[name] = command(key+'-query', 'query '+name)
        finally:
            command(key+'-close', 'clean '+name)
        infer(key+'-restored', prompts)
    idle = command('end', 'query')
    summary = dict(elapsed=time.monotonic()-started, qualification_granted=False,
                   cache=[x['cached'] for x in (a, b, c, single, repeated, alt, off_a, off_b, off_c)],
                   tokens=[x['tokens'] == y['tokens'] for x, y in
                           ((base, restored), (a, off_a), (b, off_b), (c, off_c))],
                   loaded=[x['evidence']['started_inflight'] for x in (opened, closed)])
    save('assessment', summary)
    for i in range(2):
        def report(x):
            return x['ranks'][i]['value']['report']
        check(report(first)['attempts']['hits'] > 0 and
              report(second)['attempts']['hits'] > report(first)['attempts']['hits'], 'CONTINUITY')
        for x in [second, *probs.values()]:
            v = report(x)
            check(v['attempts']['hits'] > 0 and v['attempts']['consumed'] == v['attempts']['attempts']
                  and not v['first_failure'] and not v['missing'] and not v['rejected'], 'HITS')
        check(any(k.startswith('8-') for k in report(second)['batches']), 'B8_MEMBERSHIP')
        trace = idle['ranks'][i]['value']['trace']
        check(trace['calls'] and not trace['failed'] and not trace['dropped'] and report(idle)['idle'], 'TRACE')
    check(all(summary['loaded']), 'NO_INFLIGHT')
    check(all((n or 0) > 0 if i%3 == 1 else n == 0 for i, n in enumerate(summary['cache'])), 'PREFIX')
    check(all(summary['tokens']), 'OFF_TOKENS')
    save('completed', summary)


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


def sweep():
    from dcatpfi_tools.b3_public_names import PUBLIC
    from fault_injection.b3.service_catalogue import CONTRACTS, describe
    routes = cfe_catalogue()
    listed = command('catalogue', 'list fault')
    summary = {}
    for seq,public in enumerate(routes):
        internal = PUBLIC[public]['internal_name']
        spec = CONTRACTS[internal]
        prefix = 'row'+str(describe(internal)['row'])+'-'+spec.mode+'-'
        show = command(prefix+'show', 'show '+public)
        check(show['service'] == listed['service'] and show['sites'][internal] == listed['sites'][internal],
              'BINDING_DRIFT')
        shown = show['sites'][internal]
        if 'reason' in shown:
            summary[public] = dict(reason=shown['reason'], state='not_applicable')
            save(prefix+'unsupported', summary[public])
            continue
        n = 1 if V41 else 4
        sample = [list(range(30,94))] if V41 else (
            SAMPLE['prompt'] if public==B8 else SAMPLE['prompt'][:1])
        base = infer(prefix+'base',sample,n)
        opened = command(prefix+'open','inject '+public)
        try:
            a = infer(prefix+'first',sample,n)
            first = command(prefix+'a','query '+public)
            b = infer(prefix+'later',sample,n)
            last = command(prefix+'b','query '+public)
            cfe = command(prefix+'registry-query',routes[public]['status'])
        finally:
            close = command(prefix+'close','clean '+public)
        off = infer(prefix+'restored',sample,n)
        idle = command(prefix+'idle','query')
        check(close['recovery_proven'] and not idle['active_key'] and
              all(x['value']['report']['idle'] for x in idle['ranks']) and
              all(x['idle_audit'] and x['bytes_verified'] and x['restored'] and
                  all(x[k]==0 for k in ('leases','bindings','owners','hooks')) for x in close['ranks']),
              'RECOVERY_OR_AUDIT')
        check(len({s['service'] for s in (listed,show,first,last,cfe,idle)})==1 and
              cfe['active_key']==first['active_key']==last['active_key']==opened['active_key'], 'SESSION')
        facts = []
        for i,x in enumerate(last['ranks']):
            report = x['value']['report']
            counters = report['attempts']
            prior = first['ranks'][i]['value']['report']['attempts']
            check(cfe['ranks'][i]['value']['report']['attempts']==counters and
                  x['value']['recipe']==describe(internal), 'CLI_CONTRACT')
            hit = counters['hits']>prior['hits']>0
            clean = (not report['first_failure'] and not report['missing'] and not report['rejected']
                     and counters['attempts']==counters['consumed'] and not counters['failed'])
            measured = any(e['detail']['metrics'] for e in report['examples'].values())
            if spec.persistent:
                recovery=close['ranks'][i]['final']['physical_recovery']
                check(report['persistent_writes']==1 and recovery and
                      all(y['before_sha256']==y['restored_sha256'] for y in recovery),'RESTORE_HASH')
            facts.append(dict(rank=x['rank'], hit=hit, measured=measured, clean=clean,
                              calls=counters, prior=prior, batches=report['batches']))
        passed = all(r['hit'] and r['measured'] and r['clean'] for r in facts)
        summary[public] = dict(state='passed' if passed else 'needs_review', ranks=facts, audit=True,
                               semantic=spec.version, actual=shown, prefix=prefix,
                               tokens_changed=base['tokens']!=a['tokens'] or base['tokens']!=b['tokens'],
                               restored=off['tokens']==base['tokens'], text_changed=a['text']!=base['text'])
        save(prefix+'result',summary[public])
        check(summary[public]['restored'], 'OFF_TOKEN_DRIFT')
        check(all(r['clean'] for r in facts), 'CONSUMER_ERROR')
    save('assessment', dict(items=summary, qualification_granted=False, real_elf=False))
    check(all(x['state']=='passed' or (V41 and n==B8 and x['state']=='not_applicable')
              for n,x in summary.items()), 'REVIEW')
    save('completed',dict(devices_used=True, qualification_granted=False))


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
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageWitness
        save('precheck', dict(software=software(), args=ARGS, qualification_granted=False, devices_used=False))
        return
    check(sys.argv[1] == '--offline', 'MODE')
    process = sp.Popen(['dcatpfi-service', *ARGS])
    try:
        until = time.monotonic()+1580
        while True:
            check(process.poll() is None and time.monotonic()<until, 'STARTUP')
            try:
                with urllib.request.urlopen(BASE+'/health', timeout=8) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(2)
        infer('warm-up',[list(range(30,94))] if V41 else SAMPLE['prompt'],1 if V41 else 4)
        sweep()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(100)


if __name__ == '__main__':
    launch()
