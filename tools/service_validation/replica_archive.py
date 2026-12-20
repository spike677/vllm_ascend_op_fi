"""Offline replay of native, unarmed Qwen4 DP2 cold starts from a sealed directory."""
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

from dcatpfi_tools.service_replicas import merge_views
if __package__:
    from .visual_evidence import image_waves
    from .visual_repeat import replay
else:
    from visual_evidence import image_waves
    from visual_repeat import replay


def check(ok, reason):
    if not ok:
        raise ValueError('COLD_' + reason)


def digest(data):
    return sha256(data).hexdigest()


def read(folder, expected):
    raw = folder/'evidence.tar.gz'
    check(digest(raw.read_bytes()) == expected, 'ARCHIVE')
    files = {}
    with tarfile.open(raw, 'r:gz') as tg:
        for entry in tg:
            if entry.isdir():
                continue
            check(entry.isfile() and entry.name not in files, 'MEMBER')
            files[entry.name] = tg.extractfile(entry).read()
    hashes = {k:digest(v) for k,v in files.items()}
    for phase in ('check/', 'device/'):
        manifest = json.loads(files[phase+'files.json'])
        check({k[len(phase):]:h for k,h in hashes.items() if k.startswith(phase) and
               k != phase+'files.json'} == manifest, 'MANIFEST')
    src = folder/'in'
    check(files['in/inputs.json'] == (src/'inputs.json').read_bytes(), 'INPUTS')
    inputs = json.loads(files['in/inputs.json'])
    for name,h in inputs.items():
        check(name == Path(name).name and digest((src/name).read_bytes()) == h, 'STAGED')
    check(inputs['build.json'] == hashes['in/build.json'], 'BUILD')
    return files, hashes, inputs


def verify_install(software, pre, sources):
    check(software['version'] == pre['version'] and software['sha256'] == pre['sha256']
          and 'site-packages' in software['root'] and
          all(sources.get(p) == h for p,h in software['loaded'].items()), 'INSTALL')


def views(files, hashes, run, pre, sources, names, *, observe=False):
    phases = []
    for phase in ('startup','final'):
        records = []
        paths = sorted(k for k in files if k.endswith('/discovery-'+phase+'.json'))
        for name in paths:
            record = json.loads(files[name])
            index = record['frontend']['api_index']
            root = f'device/{run}-api-{index}/'
            check(name == root+'discovery-'+phase+'.json', 'API_PATH')
            if phase == 'final':
                h = hashes[root+'discovery-startup.json']
                check(record['phase'] == 'before_stop' and record['startup_sha256'] == h
                      and files.get(root+'request-final-'+h) == b'', 'STOP_PROOF')
            for x in record['identity']:
                verify_install(x['software'], pre, sources)
                check(x['capacity'] == 8 and x['async_scheduling'] is x['prefix'] is True,
                      'BUSINESS_CONFIG')
                check({'dcatpfi_tools/service_discovery.py','dcatpfi_tools/service_replicas.py',
                       'fault_injection/b3/service_worker.py'} <= set(x['software']['loaded']),
                      'WORKER_CODE')
                if observe:
                    check('dcatpfi_tools/service_ep_observer.py' in x['software']['loaded'], 'EP_INSTALL')
            for row in record['sites']:
                check(set(row['sites']) == set(names), 'NAMES')
            records.append(record)
        summary = merge_views(records, startup=phases[0] if phases else None)
        check(summary['profile'] == 'q4' and summary['width'] == 1 and summary['lb'] == 'internal'
              and summary['run'] == run and summary['port'] == 19729, 'SCOPE')
        check(json.loads(json.dumps(summary)) == json.loads(files['device/merged-'+phase+'.json']),
              'MERGE')
        phases.append(records)
    return summary, phases


def exit_budget(pre, started, seconds):
    check(type(seconds) is int and seconds > 0, 'EXIT_BUDGET')
    argv = pre['argv']
    check(argv == started['argv'] and argv.count('--shutdown-timeout') == 1, 'EXIT_ARGV')
    i = argv.index('--shutdown-timeout')
    check(i + 1 < len(argv) and argv[i+1] == '40' and seconds < 40 and
          pre.get('worker_timeout') == started.get('worker_timeout') == str(seconds),
          'EXIT_TIMEOUT_MISMATCH')
    return dict(worker_seconds=seconds, service_seconds=40)


def audit(folder, archive, *, wheel, image, model, names, guards, worker_timeout=None):
    files, hashes, inputs = read(folder, archive)
    def doc(k):
        return json.loads(files[k+'.json'])
    pre, started = doc('check/precheck'), doc('device/starting')
    a,b = doc('check/state'), doc('device/state')
    build = doc('in/build')
    check(a['inputs'] == b['inputs'] == hashes['in/inputs.json'] and
          a['image'] == b['image'] == image and b['model'] == model and
          build['sha256'] == inputs[build['wheel']] == wheel and
          a['phase'] == 'FINISHED' and not a['devices_used'] and b['devices_used'], 'IDENTITY')
    worker = 'dcatpfi_tools.service_discovery.ReadOnlyWorker'
    if 'ep-codes' in inputs:
        check((folder/'in/ep-codes').read_bytes()==b'q4-ep-code-preflight' and
              not {'ep-observation','tp-observation','ep-scales'}.intersection(inputs) and
              pre['argv'].count('--api-server-count')==1 and
              pre['argv'][-6:-4]==['--api-server-count','1'],'CODE_INPUTS')
        worker = 'dcatpfi_tools.service_ep_code_preflight.CodeWorker'
    if 'ep-scales' in inputs:
        check((folder/'in/ep-scales').read_bytes()==b'q4-ep-scale-preflight' and
              not {'ep-observation','tp-observation'}.intersection(inputs) and
              pre['argv'].count('--api-server-count')==1 and
              pre['argv'][-6:-4]==['--api-server-count','1'],'SCALE_INPUTS')
        worker = 'dcatpfi_tools.service_ep_scale_preflight.ScaleWorker'
    if 'ep-observation' in inputs:
        check((folder/'in/ep-observation').read_bytes()==b'q4-dp2-tp1-ep2','OBSERVER')
        worker = 'dcatpfi_tools.service_ep_observer.ObserverWorker'
    check(pre['argv'] == started['argv'] and pre['argv'][-4:] == ['--worker-extension-cls',
          worker,'--middleware',
          'dcatpfi_tools.service_discovery.Discovery'] and
          pre['plugin'] is pre['trial'] is started['control'] is pre['control'] is False, 'MODE')
    guard = [json.loads(l) for l in files['bounded.jsonl'].splitlines()]
    check(all(hashes[k] == h for k,h in guards.items()) and guard[0]['phase'] == 'begin'
          and guard[-1]['phase'] == 'guard_ended' and guard[0]['time'] <= b['started'] < b['finished']
          <= guard[-1]['time'] <= guard[0]['time']+3600, 'LIMITS')
    check(all(('No running processes found in NPU %d'%i).encode() in files['device/'+k+'.txt']
              for k in ('before','after') for i in (2,5)) and doc('device/release')['removed'], 'RELEASE')
    with ZipFile(folder/'in'/build['wheel']) as z:
        sources = {k:digest(z.read(k)) for k in z.namelist() if k.endswith('.py')}
    verify_install(pre['software'], pre['software'], sources)
    result = dict(archive=archive, wheel=wheel, model=model, image=image, inputs=hashes['in/inputs.json'],
                  name=folder.name, result=b['phase'], guard=guard, release=doc('device/release'),
                  wait=b['mapping_wait'], started=b['started'], finished=b['finished'],
                  log=hashes['device/trial.log'], manifest=hashes['device/files.json'],
                  control=False, qualification_granted=False, tp_sum=False, routing_proven=False)
    log = files['device/trial.log'].decode(errors='replace')
    result['groups'] = engine_map(log)
    result['memory'] = loading(log)
    result['shutdown'] = shutdown(log)
    if any(x is not None for x in (worker_timeout, pre.get('worker_timeout'), started.get('worker_timeout'))):
        result['exit_budget'] = exit_budget(pre, started, worker_timeout)
        result['shutdown']['clean_shutdown_proven'] = (
            result['shutdown']['paired_teardown_observed'] and
            result['shutdown']['grace_seconds'] == [result['exit_budget']['service_seconds']] and
            b['phase']=='FINISHED' and result['release']['exit']==0
            and result['release']['reason']=='completed')
    if 'device/shared-memory.json' in files:
        result['ipc'] = doc('device/shared-memory')
    if b['phase'] != 'FINISHED':
        check(b['phase'] == 'FAILED' and 'device/completed.json' not in files, 'FAILURE')
        result.update(error=b['error'], business_verified=False)
        return result
    done = doc('device/completed')
    check(done['argv'] == pre['argv'] and done['run'] == started['run'] and
          done['control'] is done['trial'] is done['plugin'] is done['qualification_granted'] is False
          and result['release']['reason']=='completed', 'COMPLETION')
    census, phases = views(files, hashes, done['run'], pre['software'], sources, names,
                           observe='ep-observation' in inputs)
    if 'ep-scales' in inputs or 'ep-codes' in inputs:
        if 'ep-codes' in inputs:
            from dcatpfi_tools.service_ep_code_preflight import reconcile
        else:
            from dcatpfi_tools.service_ep_scale_preflight import reconcile
        component = reconcile.__module__.replace('.', '/')+'.py'
        if 'exit_budget' in result:
            stop=single_api_shutdown(log,census,result['exit_budget'])
            stop['clean_shutdown_proven']=(stop['paired_teardown_observed']
                    and result['release']['exit']==0 and result['release']['reason']=='completed')
            result['shutdown']=stop
        result['numerical'] = {}
        for i,label in enumerate(('startup','final')):
            single, = phases[i]
            check(all(component in x['software']['loaded'] for x in single['identity']), 'PREFLIGHT_WORKER')
            initial = phases[0] if i else None
            roster = merge_views(phases[i],startup=initial)
            replayed = reconcile(roster,single,startup=initial[0] if initial else None)
            check(replayed==doc('device/numerical-'+label),'SCALE_REPLAY')
            result['numerical'][label] = replayed
    for x in phases[0][0]['identity']:
        group = x['replica']
        rank = group['rank']
        expect = result['groups']['assigned'][str(rank)]
        check(expect['dp'] == group['engine'] == group['dp'].index(rank)
              and expect['tp'] == group['tp'].index(rank)
              and expect['ep'] == group['ep'].index(rank), 'LOG_GROUPS')
    waves = image_waves(files, hashes, pre, done, folder/'in')
    report = dict(archive=archive, build=build, image_discovery=dict(
        waves,no_control=True,trial=False,observed_calls=False))
    measurements = ['start'] + [str(i) for i in range(len(done['waves']))]
    snapshots = [json.loads(files.get('device/metrics-'+k+'.json', b'{}')).get('lines', [])
                 for k in measurements]
    result['load_split'] = load_split(done['waves'], snapshots)
    result['metric_totals'] = {key:[line for line in snapshots[-1] if line.startswith('vllm:'+key+'{')]
                               for key in ('mm_cache_hits_total','prefix_cache_hits_total',
                                           'num_requests_running','num_requests_waiting')}
    result['run'] = started['run']
    result['runtime'] = phases[0][0]['identity'][0]['runtime']
    result['settings'] = {k:phases[0][0]['identity'][0][k] for k in
                          ('eager','prefix','async_scheduling','capacity','measure','plugin')}
    result['argv_sha256'] = digest(json.dumps(done['argv']).encode())
    result['receipt_sha256'] = {k:h for k,h in hashes.items() if
        'discovery-' in k or k.startswith(('device/image-wave-', 'device/metrics-'))}
    result['counts'] = [[sum(x.get('candidate_only') is True for x in item['sites'].values())
                         for item in phase[0]['sites']] for phase in phases]
    result.update(business_verified=True, census=census, waves=waves, repeat=replay(files,report),
                  workers=[x['replica'] for x in phases[0][0]['identity']],
                  candidates=[{r['rank']:{k:v['reason'] for k,v in r['sites'].items()}
                               for r in group[0]['sites']} for group in phases],
                  encoders=[[[row.get('encoder') for row in api['status']] for api in group]
                            for group in phases])
    return result

def engine_map(log):
    """Record the groups from process initialization, separate from forward dispatch."""
    assignments, owners, comms = {}, {}, {}
    for line in log.splitlines():
        launch = re.search(r'world_size=2 rank=(\d+) local_rank=(\d+) distributed_init_method=(\S+) backend=(\S+)', line)
        if launch:
            rank,local,endpoint,backend = launch.groups()
            check(backend == 'hccl' and rank not in comms, 'WORLD_INIT')
            comms[rank] = dict(local_rank=int(local), endpoint=endpoint)
        layout = re.search(r'rank (\d+) in world size 2 is assigned as DP rank (\d+), PP rank 0, '
                           r'PCP rank 0, TP rank (\d+), ETP rank 0, EP rank (\d+),', line)
        if layout:
            rank,dp,tp,ep = layout.groups()
            check(rank not in assignments and tp == '0', 'REPLICA_LABEL')
            assignments[rank] = dict(dp=int(dp), tp=int(tp), ep=int(ep))
        experts = re.search(r'\[EP Rank (\d+)/2\].*Local/global number of experts: 128/256\. '
                            r'Experts local to global index map: (.*)',line)
        if experts:
            rank,pairs = experts.groups()
            items = [(int(a),int(b)) for a,b in re.findall(r'(\d+)->(\d+)',pairs)]
            check(len(items)==128 and sorted(a for a,b in items)==list(range(128)), 'LOCAL_MAP')
            ids = [b for a,b in sorted(items)]
            check(owners.setdefault(rank,ids)==ids, 'PLACEMENT_CHANGED')
    check(set(comms)==set(assignments)==set(owners)=={'0','1'} and
          comms['0']['endpoint']==comms['1']['endpoint'] and
          {x['dp'] for x in assignments.values()}=={0,1} and
          {x['ep'] for x in assignments.values()}=={0,1}, 'REPLICA_SET')
    check(sorted(owners['0']+owners['1'])==list(range(256)), 'EXPERT_UNION')
    return dict(assigned=assignments, backend='hccl', experts_by_ep=owners,
                local_ranks={k:x['local_rank'] for k,x in comms.items()},
                dispatch_proven=False, tp_sum=False)

def success_series(lines, *, model):
    """Keep the full series identity to detect resets and reason changes."""
    result = {}
    for line in lines:
        if type(line) is not str:
            return None
        if not line.startswith('vllm:request_success_total'):
            continue
        metric = re.fullmatch(r'vllm:request_success_total\{(.*)\}\s+(\S+)', line)
        if metric is None:
            return None
        text, value = metric.groups()
        pairs = re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"\\]*)"', text)
        if ','.join(f'{k}="{v}"' for k,v in pairs) != text or len(dict(pairs))!=len(pairs):
            return None
        labels = dict(pairs)
        try:
            number = float(value)
        except ValueError:
            return None
        ident = tuple(sorted(pairs))
        engine = labels.get('engine')
        if (engine not in ('0','1') or ident in result or not number.is_integer()
                or not 0 <= number < 2**53 or labels.get('model_name') != model):
            return None
        result[ident]=int(number)
    return result if {dict(k)['engine'] for k in result}=={'0','1'} else None


def successes(lines):
    """Historical blue fixture. Keep its exact model name and both engines."""
    series=success_series(lines,model='acceptance')
    if series is None:
        return None
    return [sum(n for k,n in series.items() if dict(k)['engine']==e) for e in ('0','1')]


def load_split(counts, snapshots):
    """Only allocate a wave when adjacent complete counter deltas reconcile."""
    check(len(counts)+1 == len(snapshots), 'METRICS_COUNT')
    counters = [successes(x) for x in snapshots]
    completed = []
    for n, before, after in zip(counts,counters[:-1],counters[1:],strict=True):
        pair = None
        if before is not None and after is not None:
            delta = [b-a for a,b in zip(before,after,strict=True)]
            if min(delta)>=0 and sum(delta)==n:
                pair = delta
        completed.append(pair)
    return dict(engine_order=[0,1], cumulative=counters, completed_by_wave=completed,
                actual_batch_proven=False, remote_expert_consumption_proven=False)

def loading(log):
    """Per-engine configured capacity. Not a concurrency or dispatch witness."""
    def fields(prefix, pattern, keys):
        result = {}
        for line in log.splitlines():
            match = re.search(prefix+r'([01])\b.*?'+pattern,line)
            if match:
                rank,*values = match.groups()
                row = {k:float(v.replace(',','')) if '.' in v else int(v.replace(',',''))
                       for k,v in zip(keys,values,strict=True)}
                check(result.setdefault(rank,row)==row,'MEMORY_DRIFT')
        return result
    worker = r'\(Worker_DP[01]_EP'
    engine = r'\(EngineCore_DP'
    return dict(
        shards_complete=bool(re.search(r'Loading safetensors checkpoint shards:.*100%.*14/14',log)),
        ple=fields(worker,r'PLE host storage: (\d+) rows x (\d+), dtype=torch.int8, ([\d.]+) GiB',
                   ('rows','width','gib')),
        load=fields(worker,r'Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds',
                    ('gib','seconds')),
        kv=fields(worker,r'Available KV cache memory: ([\d.]+) GiB',('gib',)),
        peak=fields(worker,r'Actual usage: ([\d.]+) GiB for weights, ([\d.]+) GiB for peak activation, '
                    r'([\d.]+) GiB for non-torch memory',('weights','activation','other')),
        capacity=fields(engine,r'NPU KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) '
                        r'tokens per request: ([\d.]+)x', ('tokens','length','estimate')),
        warmup=fields(engine,r'init engine .* took ([\d.]+) s',('seconds',)))

def shutdown(log):
    """Container release and normal process shutdown have separate witnesses."""
    grace = re.findall(r'Waiting up to (\d+) seconds for processes to exit', log)
    forced = re.findall(r'force killing (?:remaining |sub )process (\S+) pid (\d+)', log)
    warnings = re.findall(r'resource_tracker: There appear to be (\d+) leaked (\w+) objects', log)
    signals = re.findall(r'\(EngineCore_DP(\d+) pid=(\d+)\)[^\n]*?\[shutdown\] Executor: '
                         r'workers still running[^\n]*?sending (SIGTERM|SIGKILL) count=(\d+)', log)
    drained = re.findall(r'\(EngineCore_DP(\d+) pid=\d+\)[^\n]*?\[shutdown\] EngineCore: '
                         r'request processing complete; starting resource teardown', log)
    graceful = re.findall(r'\(EngineCore_DP(\d+) pid=\d+\)[^\n]*?\[shutdown\] Executor: '
                          r'all workers exited gracefully', log)
    tables = re.findall(r'\(Worker_DP(\d+)_EP\d+ pid=\d+\)[^\n]*?PLE registered host table released', log)
    clients = re.findall(r'\(ApiServer_(\d+) pid=\d+\)[^\n]*?API server: engine client stopped', log)
    pair = ['0', '1']
    all_exited = (all(sorted(group)==pair for group in (graceful, tables, clients, drained))
                  and not (signals or forced or warnings))
    return dict(grace_seconds=[int(x) for x in grace],
                worker_exit_by_engine=list(map(int, graceful)),
                ple_released_by_engine=list(map(int, tables)), api_clients_stopped=list(map(int, clients)),
                paired_teardown_observed=all_exited,
                drained_engines=[int(i) for i in drained],
                worker_signals=[dict(engine=int(i),pid=int(pid),signal=sig,count=int(n))
                                for i,pid,sig,n in signals],
                forced=[dict(name=name, pid=int(pid)) for name,pid in forced],
                resource_warnings=[dict(count=int(count), kind=k) for count,k in warnings],
                clean_shutdown_proven=False)

def single_api_shutdown(log, census, budget):
    """Match the in-process API client to its measured frontend and both cores.

    The direct single-server launcher logs the drain deadline on the client.
    It has no parent multiprocess frontend manager or numbered API loggers.
    """
    check(census['apis']==[0] and census['api_count']==1 and set(census['api_roster'])=={0},
          'SINGLE_API_ROSTER')
    pid=census['api_roster'][0]['pid']
    check(type(pid) is int and pid>0,'SINGLE_API_PID')
    result=shutdown(log)
    # Refuse a mixed trace, another client, reordered events, duplicate
    # acknowledgements, or a timeout observed only on the launcher.
    steps=re.findall(r'\(APIServer pid=(\d+)\)[^\n]*?\[shutdown\] '
                     r'(API server: stopping engine client[^\n]*|MPClient: start timeout=[^\n]*|'
                     r'MPClient: engine manager stopped|MPClient: complete|API server: engine client stopped)'
                     r'(?=\n|$)',log)
    timeout=str(budget['service_seconds'])+'s'
    expected=['API server: stopping engine client mode=drain timeout='+timeout,
              'MPClient: start timeout='+timeout,'MPClient: engine manager stopped',
              'MPClient: complete','API server: engine client stopped']
    pair=[0,1]
    core_budget=re.findall(r'\(EngineCore_DP(\d+) pid=\d+\)[^\n]*?\[shutdown\] '
                           r'EngineCore: start mode=drain timeout=(\d+)s',log)
    ok=(not result['api_clients_stopped'] and not result['grace_seconds'] and
        re.findall(r'Started server process \[(\d+)\]',log)==[str(pid)] and
        steps==[(str(pid),event) for event in expected] and
        sorted(core_budget)==[(str(i),str(budget['service_seconds'])) for i in pair] and
        log.count('Application shutdown complete.')==1 and
        log.index('Application shutdown complete.')>log.index('API server: engine client stopped'))
    result.update(api_pid=pid, single_client_drain_observed=ok,
                  api_clients_stopped=[0] if ok else [],
                  paired_teardown_observed=ok and
                  all(sorted(result[k])==pair for k in ('worker_exit_by_engine','ple_released_by_engine',
                                                        'drained_engines')) and
                  not any(result[k] for k in ('worker_signals','forced','resource_warnings')))
    return result
