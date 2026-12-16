"""Offline, fail-closed check for the maintenance exit control on 2 and 5."""
import hashlib
import json
from pathlib import Path

import numpy as np

from alarm_review64 import devices
from service_review20 import OUTPUT, read_archive
from service_recovery20 import check


def signature(a):
    return hashlib.sha256(a.astype('<f4').tobytes()).hexdigest()


def reference(rank):
    i = np.arange(128*64, dtype=np.int32).reshape(128,64)
    j = np.arange(64*128, dtype=np.int32).reshape(64,128)
    return ((i*7+rank+1)%3-1) @ ((j*11+2*rank+1)%5-2)


def verify_numeric(row, rank):
    check((row['rank'], row['device'], row['backend']) == (rank, rank, 'hccl')
          and row['qualification_granted'] is False, 'RANK')
    expected = [dict(dtype=dtype, step=step, local=signature(reference(rank)),
                     total=signature(reference(0)+reference(1)), matrix_equal=True, sum_equal=True)
                for dtype in ('torch.bfloat16','torch.float32') for step in range(3)]
    check(row['checks']==expected, 'NUMERIC_REFERENCE')


def compare(a,b):
    check(a['prompts']==b['prompts'] and a['tokens']==b['tokens']
          and len(a['tokens'])==len(a['prompts']) and all(a['tokens']), 'CONTROL_DRIFT')


def review(local=Path('.codex-tmp')):
    tags=('health65b','plainvm7','vrl21')
    archives=[read_archive(local/('dcat-blue-1215-service-'+tag)) for tag in tags]
    d,h,m=archives[0]
    plain,_,p=archives[1]
    load,_,l=archives[2]
    def get(store,key):
        return json.loads(store['device/'+key+'.json'])
    report=json.loads((OUTPUT/'health65b-review.json').read_bytes())
    check(m['archive']==report['archive'] and report['guard_ended']
          and report['no_process_after']==[2,5] and report['release']['exit']==0
          and report['release']['removed'] and report['release']['reason']=='plain'
          and report['device']['result']=='FINISHED', 'RELEASE')
    check(m['model']==p['model']==l['model'] and len({get(data,'state')['image']
          for data,_,_ in archives})==1, 'CONTROL_ID')
    check(get(d,'completed')==get(plain,'completed') and get(d,'completed')['plain']
          and not any(k.startswith(('device/ops/', 'device/attempt-')) for k in d), 'NO_INJECTION')
    health={k:devices(d['device/'+k+'.txt'].decode()) for k in ('before','after')}
    check(all(v=={'2':'OK','5':'OK'} for v in health.values()), 'CARD_HEALTH')
    ranks=[get(d,f'health-{r}') for r in range(2)]
    for r,row in enumerate(ranks):
        verify_numeric(row,r)
    compare(get(d,'warm-up'),get(plain,'warm-up'))
    short=get(plain,'baseline')
    check(list(map(len,short['prompts']))==[64,63,62] and all(len(t)==4 for t in short['tokens']), 'SHORT')
    for key in ('baseline','health-short-0','health-short-1'):
        compare(get(d,key),short)
    lengths=[]
    for repeat in range(2):
        for i in range(3):
            query=get(d,f'health-long-{repeat}-{i}')
            check(len(query['tokens'])==1 and len(query['tokens'][0])==4,'LONG')
            lengths.append(len(query['prompts'][0]))
            for wave in range(2):
                for stage in ('base','restored'):
                    compare(query,get(load,f'attempt-0/load-{wave}/{stage}-{i}'))
    check(lengths==[448,447,447]*2,'LONG_LENGTH')
    return dict(archives={t:a['archive'] for t,(_,_,a) in zip(tags,archives)},
                image=report['device']['image'],model=m['model'],health=health,ranks=ranks,
                short_sequences=9,long_lengths=lengths,tokens_equal=True,
                release=report['release'],shutdown_warning=report['cleanup_warning'],
                captured={k:v for k,v in h.items() if k.startswith('device/health-')},
                control_passed=True,prior_injection_reclassified=False,qualification_granted=False)


if __name__=='__main__':
    result=review()
    (OUTPUT/'health-check65.json').write_bytes((json.dumps(result,indent=2,sort_keys=True)+'\n').encode())
    print(result['archives'],result['control_passed'])
