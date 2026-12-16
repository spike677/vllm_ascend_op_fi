"""Offline incident reconstruction. Never converts an interrupted gate into a pass."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

from service_review20 import read_archive, OUTPUT
from service_recovery20 import check, check_clean, check_output
from service_load_review20 import boundary, verify_disabled

TAGS = ('qr21b', 'qre21', 'qre21b', 'qre21c', 'qre21d', 'qrl21', 'vr21', 'vre21', 'vrl21')
CST = timezone(timedelta(hours=8))


def devices(snapshot):
    pairs = re.findall(r'^\|\s+([25])\s+910B4\s*\|\s*([^| ]+)', snapshot, re.M)
    check(len(pairs) == 2 and set(dict(pairs)) == {'2', '5'}, 'CARD_IDENTITY')
    return dict(pairs)


def load_case(d, hashes, image, i):
    root = f'device/attempt-0/load-{i}/'
    def get(name):
        return json.loads(d[root+name+'.json'])
    start, stop, idle = map(get, ('open', 'close', 'idle'))
    check_clean(stop, idle, False)
    a, b = [op['evidence']['stamp'] for op in (start, stop)]
    check(a['action'] == 'enable' and b == dict(a, action='disable')
          and idle['service'] == a['service'] and start['exit_code'] == idle['exit_code'] == 0,
          'SESSION')
    trans = [boundary(op, verb, prefix=False) for op, verb in ((start,'enable'), (stop,'disable'))]
    runs = [[get(f'{stage}-{j}') for j in range(3)] for stage in ('base','active','restored')]
    verify_disabled(runs, idle['identity'])
    results = []
    for base, active, off in zip(*runs):
        check(base['prompts'] == active['prompts'] == off['prompts'], 'INPUT_DRIFT')
        results.append(check_output(base, off, idle['identity'], image, development=True))
    ranks = []
    waves = ('one','pair','eight','batch-1','batch-2','batch-8','last')
    for r in stop['ranks']:
        rank = r['rank']
        check(r['boot'] == next(t['boot'] for t in idle['identity'] if t['rank']==rank)
              and r['service']==a['service'] and r['generation']==a['generation']
              and r['owner']==a['owner'] and r['synchronized'], 'CLOSE_ID')
        track = {}
        prev = 0
        for stage in waves+('close',):
            if stage == 'close':
                rep = r['final']
            else:
                view = get(stage)
                check(view['identity']==idle['identity'] and view['active_key']['owner']==a['owner']
                      and view['active_key']['key'][2]==a['generation'], 'QUERY_ID')
                rep = next(t['value']['report'] for t in view['ranks'] if t['rank']==rank)
            cnt = rep['attempts']
            check(cnt['attempts']==cnt['failed']+cnt['consumed']==rep['steps']
                  and cnt['consumed']==cnt['hits']+cnt['skips'] and cnt['failed']>=prev,
                  'LOSSY_COUNTERS')
            track[stage] = cnt['failed'] - prev
            prev = cnt['failed']
        ranks.append(dict(rank=rank,counts=cnt,first_error=rep['first_failure'],
                          per_interval_failures=track,seen_paths=rep['paths'],restored=r['restored'],
                          idle=r['idle_audit'],bytes_verified=r['bytes_verified']))
    return dict(mode=rep['mode'],ranks=ranks,transitions=trans,output=results,
                first_prompts=[len(v['prompts'][0]) for v in runs[0]],
                receipts={k:hashes[root+k+'.json'] for k in ('open','close','idle',*waves)},
                accepted=False)


def item(tag, local):
    folder = local/('dcat-blue-1215-service-'+tag)
    d, hashes, info = read_archive(folder)
    check(info['archive']==json.loads((folder/'evidence.json').read_bytes())['local_archive_sha256'],
          'TRANSFER_HASH')
    out = dict(tag=tag,archive=info['archive'],wheel=info['build']['sha256'],
               inputs=info['inputs'],stage=info['check']['result'])
    if 'window' not in info:
        check(tag=='qre21c' and not any(k.startswith('device/') for k in hashes), 'UNEXPECTED_CHECK')
        return dict(out, category='tool_preparation',error=info['check']['error'])
    check(info['guard_ended'], 'GUARD')
    out.update({k:datetime.fromtimestamp(info['window'][k],CST).isoformat(timespec='seconds')
                for k in ('started','finished')})
    for point in ('before','after'):
        key='device/'+point+'.txt'
        out[point]=devices(d[key].decode())
        out[point+'_sha256']=hashes[key]
    out['error']=info['device']['error']
    out['process_cleanup_warning']=info['cleanup_warning']
    if out['error']=='TARGET_DEVICE_ASSIGNED':
        check(not any(k.startswith('device/attempt-') for k in hashes),'UNEXPECTED_SERVICE')
        return dict(out,category='resource_conflict')
    check(out['error'] is None and json.loads(d['device/release.json'])['removed'],'UNCLOSED')
    out['category']='reference' if tag=='qr21b' else 'preserve_recheck_numerics'
    if tag=='vrl21':
        check(all('No running processes found in NPU '+str(n)+' ' in d['device/after.txt'].decode()
                  for n in (2,5)), 'PROCESS_LIVE')
        out['category']='load_rejected'
        out['cases']=[load_case(d,hashes,info['check']['image'],i) for i in range(2)]
        out['release']=json.loads(d['device/release.json'])
        check(json.loads(d['device/attempt-0/after-revoke.json'])['active_key'] is None,'ACTIVE')
    return out


if __name__=='__main__':
    entries=[item(k,Path('.codex-tmp')) for k in TAGS]
    result=dict(windows=entries, qualification_granted=False, hardware_causality='unresolved')
    (OUTPUT/'alarm-review64.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    for x in entries:
        print(x['tag'],x.get('started'),x.get('finished'),x['category'],x.get('process_cleanup_warning'))
