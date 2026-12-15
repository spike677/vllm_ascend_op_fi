"""Assemble an evidence-backed field-only bill of materials from closed windows."""
from pathlib import Path
import json
import zipfile
from v4_1214 import OUT as O,sha,pack,D
from routes18 import check
F=O/'field18'
R=O/'review18'
CONFIG={'q4':('yellow-kit-q4-r1','f202cd51719e',28),
        'v41':('yellow-kit-v41-r4','839fe369570b',25),
        'v4':(None,'2540c3dda06f',15)}
WINDOWS={'q4':['q4-field18b-r2','q4-field18c-r1','q4-field18d-r1','q4-field18e-r1'],
         'v41':['v41-dspair-r3']}
USAGE=['start_q4.py','start_v41.py','field_host18.py','return18.py']

def digest(path):return sha(path.read_bytes())
def read(path):return json.loads(path.read_bytes())

def contents(m):
    tag,k,count=CONFIG[m]
    z=F/(m+'-field18-'+k+'.zip')
    h=digest(z)
    g=R/(m+'-nodevice-'+k+'.json')
    gate=read(g)
    check(h.startswith(k) and h==gate['zip_sha256'] and gate['checker_sha256']==digest(D/'target_check18.py'),'ARCHIVE')
    check(gate['status']=='PASSED' and not gate['devices_used'] and not gate['model_loaded']
          and not gate['qualification_granted'] and not gate['hccl']['collective_called'] and len(gate['wheels'])==4,'PREFLIGHT')
    if m!='q4':check(gate['controller_cpu8']=='PASSED','CPU_CONTROL')
    prefix='increment/' if m!='q4' else ''
    with zipfile.ZipFile(z) as src:
        spec=json.loads(src.read(prefix+'manifest18.json'))
        check(count==len(spec) and set(spec)==set(gate['rows']),'PACKAGE_ROWS')
        for r,x in spec.items():
            check(x['row']==int(r) and x['version']==sha(pack(x['implementation'])),'ROW_IDENTITY')
        groups={} if m!='q4' else {name.split('/')[1]:json.loads(src.read(name))['rows']
                  for name in src.namelist() if name.endswith('/qkv-site.json')}
        inventory=sha(src.read(prefix+'SHA256SUMS'))
    return dict(tag=tag,zip=z.name,zip_sha256=h,bytes=z.stat().st_size,inventory_sha256=inventory,
                target_check=g.name,target_check_sha256=digest(g),image=gate['image_id'],profiles=groups,
                packaged=sorted(map(int,spec)),provisional=sorted(int(k) for k,r in spec.items() if r['provisional']),
                versions={n:s['version'] for n,s in spec.items()},missing=sorted(set(range(1,42))-set(map(int,spec))),
                qualification_granted=False)

def close(m,d,windows):
    used={}
    results=[]
    for key in windows:
        p=R/(key+'-review.json')
        a=read(p)
        check(a['source']=='blue' and a['model']==m and a['zip_sha256']==d['zip_sha256'],'MODEL_ZIP')
        check(a['closed'] and not a['failure'] and not a['qualification_granted'],'CLOSE')
        check(digest(O/('dcat-blue-1214-'+key+'-input.json'))==a['input_sha256'],'INPUT')
        check(set(a['observed'])==set(map(int,a['rows'])) and a['observed'],'ROWS')
        if m=='q4':
            check(set(a['observed'])==set(d['profiles'][a['profile']]),'GROUP')
        changed=[]
        recovery=[]
        exact=[]
        novel=[]
        for k,x in a['rows'].items():
            check(k not in used and d['versions'][k]==x['version'] and
                  x['observed'] and x['status']=='OBSERVED','EVIDENCE')
            end=x['phases']['inject']
            check(end['idle'] and len(end['counts'])==2 and any(min(y)>0 for y in end['counts'].values()),'HIT')
            if end['changed']:changed.append(int(k))
            if end['restored_tokens']:exact.append(int(k))
            if end.get('health_exact_controls',end['restored_tokens']):recovery.append(int(k))
            if end.get('outside_observations',bool(end['changed'])):novel.append(int(k))
            used[k]=p.name
        results.append(dict(review=p.name,review_sha256=digest(p),archive_sha256=a['archive_sha256'],
                     seconds=a['elapsed_seconds'],files=a['archived_file_count'],profile=a['profile'],rows=a['observed'],
                     token_changed=sorted(changed),fault_outside_controls=sorted(novel),token_matches_first=sorted(exact),token_matches_controls=sorted(recovery),field_difference=a['field_difference']))
    check(sorted(map(int,used))==d['packaged'],'LIVE_COVERAGE')
    d.update(windows=results,evidence=used,development_only=True,
             blue_scope='A2 TP2 Qwen4 real weights' if m=='q4' else 'A2 TP2 EP2 V4.1 quantized four-layer dummy')
    return d

def seal():
    data={m:contents(m) for m in CONFIG}
    for m in WINDOWS:close(m,data[m],WINDOWS[m])
    cpu=read(R/'cpu18.json')
    check(cpu['passed'] and cpu['failures']==cpu['errors']==0 and cpu['count']>=20,'CPU')
    for n,v in cpu['files'].items():check(digest(D/n)==v,'CPU_CODE:'+n)
    for n,v in cpu['host'].items():check(digest(F/n)==v,'HOST_CODE:'+n)
    targets=read(R/'targets.json')
    for m in CONFIG:
        check(set(targets[m]['rows'])==set(map(str,range(1,42))),'TARGET_ROWS')
        check(sorted([int(k) for k,x in targets[m]['rows'].items() if x['profile']])==data[m]['packaged'],'TARGET_LIST')
    pair=read(O/('dcat-blue-1214-'+WINDOWS['v41'][0]+'-review.json'))
    check(pair['complete'] and pair['dummy'] and pair['tp']==pair['ep']==2 and
          pair['zip_sha256']==data['v41']['zip_sha256'] and not pair['qualification_granted'],'DS_PAIRS')
    check(data['q4']['tag'] and 41 not in data['q4']['packaged'] and 41 in data['v41']['provisional'],'SCOPE')
    doc=dict(schema='yellow-field-18',models=data,qualification_granted=False,latest_changed=False,
             host_sha256={f:digest(F/f) for f in USAGE},cpu_report_sha256=digest(R/'cpu18.json'),
             target_report_sha256=digest(R/'targets.json'),onsite_verified=[])
    doc['return_tests']={p.name:digest(p) for p in sorted(R.glob('*-return-negative.json'))}
    doc['review_sources']={n:digest(D/n) for n in ['import18.py','check_return18.py','review_field18.py',
                           'review_pair17.py','review_qvision17.py','review_qkv17.py','qchecks17.py','release18.py']}
    (F/'release.json').write_bytes(pack(doc))
    sums=sorted(USAGE+['README.md','release.json']+[i['zip'] for i in data.values()])
    (F/'SHA256SUMS').write_bytes(''.join(digest(F/n)+'  '+n+'\n' for n in sums).encode())
    for m in WINDOWS:print(m,data[m]['tag'],data[m]['zip_sha256'],len(data[m]['packaged']))
    print('release.json',digest(F/'release.json'),'SHA256SUMS',digest(F/'SHA256SUMS'))

if __name__=='__main__':seal()
