"""Keep a failed measurement and independently prove or reject its recovery."""
import json
from pathlib import Path
import sys
import traceback

from q4_compare19 import pack
from service_audit20 import audit, validate_archive
from service_review20 import read_archive, OUTPUT
from service_recovery20 import check


def diagnose(tag):
    data, hashes, info = read_archive(Path('.codex-tmp/dcat-blue-1215-service-'+tag))

    def read(k):
        return json.loads(data['device/'+k+'.json'])

    try:
        validate_archive(data, read, hashes, info)
    except ValueError as exc:
        first = str(exc)
        trace = [dict(file=Path(f.filename).name, line=f.lineno, function=f.name)
                 for f in traceback.extract_tb(exc.__traceback__)]
    else:
        raise ValueError('FAILED_MEASUREMENT_EXPECTED')
    check(info['guard_ended'] and info['device']['result']=='FINISHED' and read('listener')['measure']
          and read('release')['removed'] and read('release')['exit']==0 and
          all('No running processes found in NPU '+str(n)+' ' in data['device/after.txt'].decode()
              for n in (2,5)), 'RELEASE')
    errors, rows = [], []
    for path in sorted(data):
        if not path.startswith('device/checkpoint-') or not path.endswith('.json'):
            continue
        cp = json.loads(data[path])
        check(cp['deployment']==read('identity')['id'] and
              all(hashes['device/'+k]==v for k,v in cp['files'].items()), 'CHECKPOINT_HASH')
        prefix, = {k[:-len('result.json')] for k in cp['files'] if k.endswith('/result.json')}
        check(read(prefix+'result')==cp['result'], 'RESULT')
        r = audit(cp['public'],cp['result'],read,data,hashes,info['installed']['sha256'],
                  prefix,True,metric_errors=errors)
        ranks = sorted(a['rank'] for a in r['ranks'] if a['idle_audit'])
        check(r['recovered'] and r['audit'] and ranks==[0,1] and r['measured_native'], 'REVIEW')
        keys = {}
        for rank in read(prefix+'query-3')['ranks']:
            for sample in rank['value']['report']['examples'].values():
                for x in sample.get('reads',[]):
                    if 'reference' in x:
                        keys[x['key']]=dict(cpu=x['reference']['key'],source=x['source'],rank=rank['rank'])
        rows.append(dict(row=r['row'],mode=r['mode'],ranks=ranks,checkpoint=hashes[path],
                         distinct_written_keys=keys,exact_sha=sum(k==v['cpu'] for k,v in keys.items()),
                         measured=r['passed'],recovered=r['recovered'],idle=r['audit'],
                         token_drift=r['off_token_difference']))
    check(errors and first==errors[0]['reason'] and any(not r['measured'] for r in rows), 'REJECTION')
    out = dict(archive=info['archive'],release=read('release'),wheel=info['build']['sha256'],
               first_error=first,trace=trace,errors=errors,diagnostic_only=True,accepted=False,
               qualification_granted=False,rows=rows)
    path=OUTPUT/(tag+'-failed-review.json')
    check(not path.exists() or json.loads(path.read_bytes())==out, 'KEEP_FIRST_ERROR')
    if not path.exists():
        path.write_bytes(pack(out))
    print(errors,[(r['row'],r['ranks'],r['measured'],r['idle'],r['token_drift'],r['exact_sha'],
                  len(r['distinct_written_keys'])) for r in rows])


if __name__=='__main__':
    diagnose(sys.argv[1])
