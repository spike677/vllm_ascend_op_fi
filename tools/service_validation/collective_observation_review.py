"""Offline evidence for a synchronous Python TP2 SUM. No inference about Native symbols."""
from collections import Counter
from hashlib import sha256
import json
import tarfile


def check(ok, reason):
    if not ok:
        raise ValueError('TP_OBS_' + reason)


def close_over(row, members, q4):
    """Check one real path. Preserve a divergent route for independent follow-up."""
    check(row['reader_returned'], 'READER_INCOMPLETE')
    events = row['events']
    kinds = [(e['kind'],e['enter']) for e in events]
    if any(kind in ('scatter','dist_scatter') for kind,_ in kinds):
        return 'scatter'
    if not all(e['tp'] is True for e in events):
        return 'other_group'
    if any(e['value']['dtype']=='torch.int8' for e in events if 'value' in e):
        return 'integer'
    if kinds != [('group',True), ('dist',True), ('dist',False), ('group',False)]:
        return 'unresolved'
    a,b,c,d = events
    check(a['ranks']==d['ranks']==members and a['name']==d['name'], 'MEMBERS')
    check(b['communicator'] and a['projection'] and b['projection'] and
          a['linear'] and b['linear'], 'OWNER')
    check(b['sum'] and c['sum'] and b['synchronous'] and c['synchronous'] and c['none_return'],
          'DIST_CALL')
    send, recv = b['value'], c['value']
    check(a['value']==send and recv==d['value'] and send['ptr']==recv['ptr'] and
          send['stream']==recv['stream'], 'IN_PLACE')
    total = sum(n for _,n in row['scheduled'])
    check(len({key for key,_ in row['scheduled']})==len(row['scheduled']) and
          all(type(n) is int and n>0 for _,n in row['scheduled']), 'SCHEDULE')
    for x in (send, recv, row['output'], row['read']):
        check(x['dtype']=='torch.bfloat16' and x['device']==send['device'] and
              x['shape']==[total,2048 if q4 else 5120] and type(x.get('words')) is list and
              len(x['words'])==64 and all(type(w) is int and -32768 <= w <= 32767 for w in x['words'])
              and type(x.get('ptr')) is int and x['ptr'] > 0 and type(x.get('sha256')) is str
              and len(x['sha256'])==64,
              'BF16_GEOMETRY')
    check(row['output']==row['read'] and row['read']['words']==recv['words'] and
          row['read']['sha256']==recv['sha256'] and (not q4 or row['output']==recv),
          'READBACK')
    return 'tp_bf16_sum'


def check_numbers(rows):
    """Distinct local values and a real group record are separate requirements."""
    import torch
    def unpack(sample):
        x = torch.tensor(sample['words'], dtype=torch.int16).view(torch.bfloat16).float()
        check(bool(torch.isfinite(x).all()), 'NONFINITE')
        return x
    left, right = [unpack(row['events'][1]['value']) for row in rows]
    expected = (left + right).to(torch.bfloat16).float()
    check(bool(torch.isfinite(expected).all()), 'RANGE')
    check(all(torch.equal(unpack(row['events'][2]['value']),expected) for row in rows), 'SUM')
    check(len({row['events'][2]['value']['sha256'] for row in rows})==1, 'RECEIVE_BYTES')
    return int((left != right).sum())


def join(reports, members, q4):
    check(len(reports)==len(members)==2 and len(set(members))==2 and
          all(type(k) is int and k >= 0 for k in members), 'TP2')
    sites = [r['site'] for r in reports]
    check([s['rank'] for s in sites]==members and len({s['boot'] for s in sites})==2 and
          all(s['ranks']==members and s['boot'] for s in sites), 'ORDER_OR_BOOT')
    for key in ('path','reader','backend','communicator','name'):
        check(sites[0][key]==sites[1][key], 'SITE_'+key)
    check(all(r['schema']==1 and r['finished'] and not r['errors'] and not r['pending']
              and not r['native_proven'] and not r['qualification_granted']
              and len(r['rows'])==r['steps'] for r in reports), 'UNFINISHED')
    a,b = reports
    check(a['steps']==b['steps'] and a['steps']>0 and a['sources']==b['sources'], 'DRIFT')
    counts = Counter()
    steps = []
    for i, rows in enumerate(zip(a['rows'],b['rows'],strict=True), 1):
        x,y = rows
        check(x['step']==y['step']==i and x['scheduled']==y['scheduled'], 'RANK_PAIR')
        route, peer = [close_over(row,members,q4) for row in rows]
        check(route==peer, 'ROUTE_MISMATCH')
        counts[route] += 1
        info = dict(step=i, branch=route, scheduled=[n for _,n in x['scheduled']])
        if route=='tp_bf16_sum':
            check(all(row['events'][0]['name']==sites[0]['name'] for row in rows), 'GROUP')
            info['different_input_words'] = check_numbers(rows)
            info['sample_count'] = 64
        steps.append(info)
    return dict(steps=steps, counts=dict(counts), truncated=any(r['limited'] for r in reports),
                members=members, site=sites[0]['path'], reader=sites[0]['reader'],
                native_proven=False, injection_tested=False, qualification_granted=False)


def check_lifecycle(tf, proof, stack):
    from io import BytesIO
    from zipfile import ZipFile
    check(len(tf.getnames())==len(set(tf.getnames())), 'DUPLICATE_MEMBER')
    def read(name):
        info = tf.getmember(name)
        check(info.isfile(), 'REGULAR_FILE')
        return tf.extractfile(info).read()
    def doc(name):
        return json.loads(read(name+'.json'))

    manifest = doc('in/build')
    wheel = read('in/'+manifest['wheel'])
    check(sha256(wheel).hexdigest()==manifest['sha256']==proof['build']['sha256']
          and manifest['clean_builds']==2 and not manifest['qualification_granted'], 'WHEEL')
    module = 'dcatpfi_tools/service_tp_observer.py'
    with ZipFile(BytesIO(wheel)) as build:
        digest = sha256(build.read(module)).hexdigest()
    for side in ('check','device'):
        s = doc(side+'/state')
        check(s['inputs']==proof['inputs']==sha256(read('in/inputs.json')).hexdigest()
              and s['phase']=='FINISHED' and s['devices_used'] is (side=='device')
              and not s['qualification_granted'] and s['image']==stack['image'], 'WINDOW')
    events = [json.loads(line) for line in read('bounded.jsonl').splitlines()]
    check(events[0]['phase']=='begin' and events[-1]['phase']=='guard_ended'
          and not any(e['phase'] in ('health_hold','check_error') for e in events),'GUARD')
    check(sha256(read('device/files.json')).hexdigest()==proof['device_manifest']
          and sha256(read('check/files.json')).hexdigest()==proof['preflight_sha'], 'INDEX')
    before = doc('check/precheck')
    done = doc('device/completed')
    check(before['argv']==done['argv'] and not before['control'] and not before['trial'] and
          not before['plugin'] and 'dcatpfi_tools.service_tp_observer.ObserverWorker' in done['argv'],
          'ENTRY')
    for ident in doc('device/discovery-startup')['identity']:
        actual = ident['software']
        check(actual['sha256']==before['software']['sha256'] and
              actual['loaded'].get(module)==digest, 'INSTALLED_CODE')


def business_frames(doc, raw, q4):
    waves = [[0],[1],[2,3],[4,5,6],[4,5,6]] if q4 else [[0],[1],[2],[2]]
    check(doc('device/completed')['waves']==list(map(len, waves)), 'WAVES')
    ids, lengths = set(), []
    for k, indices in enumerate(waves):
        name = 'device/image-wave-'+str(k)
        report = doc(name)
        for i, rec in zip(indices, report['wire'], strict=True):
            data = raw(name+'-image-'+str(i)+'.raw')
            obj = json.loads(data)
            check(sha256(data).hexdigest()==rec['reply_sha256'] and rec['id']==obj['id']
                  and obj['id'] not in ids and obj['usage']==rec['usage'], 'REQUEST')
            ids.add(obj['id'])
            item, = obj['choices']
            check(item['index']==0 and item['token_ids']==rec['tokens'] and
                  len(item['token_ids'])==obj['usage']['completion_tokens']==4, 'REPLY')
            usage = obj['usage']
            cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens',0)
            lengths.append(usage['prompt_tokens']-cached+usage['completion_tokens']-1)
    return lengths


def mapping(receipt, abi, workers, wheel):
    """Join only against this run's actual PIDs and target stack, never by SONAME alone."""
    from pathlib import PurePosixPath
    check(receipt['image']==abi['image'] and receipt['wheel']==wheel and
          receipt['level']=='S2' and not receipt['actual_operator_execution']
          and not receipt['qualification_granted'], 'LIB_SCOPE')
    tp = [x['rank'] for x in workers]
    check(len(tp)==len(set(tp))==len(receipt['ranks'])==2 and receipt['tp']==tp
          and len({r['pid'] for r in workers})==2 and len({r['boot'] for r in workers})==2
          and all(x['tp']==tp and (x['ep'] or [])==receipt['ep'] for x in workers), 'LIB_MEMBERS')
    expected = {v['path']:v['sha256'] for v in abi['libraries'].values()}
    expected.update(abi['torch_npu_files'])
    names = {PurePosixPath(k).name for k in expected}
    check('libhccl.so' in names and 'libtorch_npu.so' in names and len(names)==len(expected),
          'LIB_SET')
    for path, digest in expected.items():
        check(path in receipt['libraries'] and receipt['libraries'][path]['path']==path and
              receipt['libraries'][path]['sha256']==digest, 'LIB_IDENTITY')
    actual = {r['rank']:r for r in receipt['ranks']}
    check(set(actual)==set(tp), 'LIB_RANK')
    for worker in workers:
        member = actual[worker['rank']]
        check(member['pid']==worker['pid'] and worker['versions']['torch-npu']==abi['torch_npu'],
              'LIB_PROCESS')
        paths = [p for p in member['libraries'] if PurePosixPath(p).name in names]
        check(len(paths)==len(expected) and set(paths)==set(expected), 'LIB_CONFLICT')
    return dict(paths=expected, checked_pids=len(tp), native_call_proven=False)


def review(folder, stack, *, mapped=None, abi=None):
    """Verify artifact, source and lifecycle receipts before replaying any TP step."""
    archive = folder/'evidence.tar.gz'
    proof = json.loads((folder/'evidence.json').read_bytes())
    digest = sha256(archive.read_bytes()).hexdigest()
    check(proof['local_archive_sha256']==digest and proof['phase']=='FINISHED' and
          proof['image']==stack['image'] and proof['guard_ended'], 'ARCHIVE')
    with tarfile.open(archive) as tf:
        check_lifecycle(tf, proof, stack)
        def raw(k):
            return tf.extractfile(k).read()

        def doc(k):
            return json.loads(raw(k+'.json'))

        for scope, index in [('in','inputs'),('check','files'),('device','files')]:
            for key, expected in doc(scope+'/'+index).items():
                check(sha256(raw(scope+'/'+key)).hexdigest()==expected, 'FILES')
        check(raw('in/tp-observation') == b'tp2-attention-sum' and
              doc('in/build')['sha256']==proof['build']['sha256'], 'ARTIFACT')
        startup = doc('device/discovery-startup')
        done = doc('device/discovery-final')
        completed = doc('device/completed')
        release = doc('device/release')
        check(completed['discovery'] and not completed['trial'] and not completed['plugin']
              and not completed['qualification_granted'] and release['reason']=='completed'
              and release['removed'] and done['phase']=='before_stop' and
              done['startup_sha256']==sha256(raw('device/discovery-startup.json')).hexdigest(),
              'LIFECYCLE')
        for key in ('members','identity','sites'):
            check(done[key]==startup[key], 'BOOT_CHANGE')
        members = done['members']
        q4 = doc('in/profile')['model']=='q4'
        reports = []
        for view in (startup,done):
            check(not (view['bindings'] or view['qualification_granted'] or view['plugin']) and
                  len(view['status'])==len(view['identity'])==2, 'UNARMED')
            for rank, identity, status in zip(members,view['identity'],view['status'],strict=True):
                obs = status['tp_observation']
                site = obs['site']
                check(identity['rank']==rank==status['rank']==site['rank'] and
                      identity['boot']==status['boot']==site['boot'] and
                      identity['tp']==members and status['ok'] and status['binding'] is None and
                      status['report']==dict(idle=True,pins=0) and status['trace'] is None and
                      not identity['plugin'] and not identity['measure'] and identity['eager'] and
                      identity['profile']==('q4-tp2' if q4 else 'v41-tp2-ep2'), 'WORKER')
                if view is startup:
                    check(not obs['finished'] and not obs['rows'] and not obs['errors'], 'START')
                else:
                    reports.append(obs)
        check((mapped is None)==(abi is None), 'PARTIAL_LIB_PROOF')
        libraries = None if mapped is None else mapping(mapped,abi,done['identity'],proof['build']['sha256'])
        sources = reports[0]['sources']
        for name, info in sources.items():
            path = next((p for p in stack['files'] if info['path'].endswith('/'+p)), None)
            if name in ('group','scatter','project') or '.' in name:
                check(path and stack['files'][path]==info['sha256'], 'STACK_'+name)
        result = join(reports,members,q4)
        lengths = business_frames(doc,raw,q4)
        totals = Counter()
        for row in reports[0]['rows']:
            for key, n in row['scheduled']:
                totals[key] += n
        result['scheduled_lengths'] = sorted(totals.values())
        result['response_lengths'] = sorted(lengths)
        result['same_lengths'] = result['scheduled_lengths']==result['response_lengths']
        result['request_order_proven'] = False
        check(all(e['value']['device'].startswith('npu:') and e['value']['stream'] is not None
                  for rep in reports for row in rep['rows'] for e in row['events'] if 'value' in e),
              'DEVICE')
        return dict(result, archive=digest, wheel=proof['build']['sha256'], image=proof['image'],
                    libraries=libraries, backend=reports[0]['site']['backend'],
                    communicator=reports[0]['site']['communicator'],
                    waves=completed['waves'], source_hashes={k:v['sha256'] for k,v in sources.items()},
                    reader_scope='Python consumer argument and return', devices_used=True,
                    release=release['reason'], schema=1)
