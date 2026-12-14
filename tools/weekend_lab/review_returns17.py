"""Validate the standalone return reader against archived files and negative fixtures."""
from pack_field17 import BASE,OUT,GROUPS,json,pack,sha,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from q4_field17 import canonical
from replay_field17 import check as replay
sys.path.insert(0,str(OUT/'field-candidates'))
from return_q4 import check

def live(label):
    root=BASE/('dcat-blue-1214-q4-'+label)
    hashes=json.loads((root/'SHA256SUMS.json').read_bytes())
    with TemporaryDirectory() as tmp:
        p=Path(tmp)
        out=p/'row-18'
        out.mkdir()
        for f in [root/'field.json',*root.glob('return-18-*')]:
            data=f.read_bytes()
            assert sha(data)==hashes[f.name]
            dst=p/f.name if f.name=='field.json' else out/f.name.removeprefix('return-18-')
            dst.write_bytes(data)
        pin=sha(canonical(json.loads((p/'field.json').read_bytes())))
        summary=check(p,18,pin)
        assert summary['status']==('STOP_REQUIRED' if label=='fieldtrial-r1' else 'REVIEW_REQUIRED')
        if label=='fieldtrial-r1':
            summary['error']=json.loads((out/'18-refusal.json').read_bytes())['details'][0]['error'].strip().splitlines()[-1]
            assert '/evidence/base0.json' in summary['error']
            assert all(w['idle'] for w in json.loads((out/'18-observe-audit.json').read_bytes()))
            assert all(w['restored'] and w['writes']==0 for w in json.loads((out/'18-observe-close.json').read_bytes()))
            summary.update(observe_writes=[0,0],audit_idle=[True,True])
        return summary

def fixture(g,n):
    root=BASE/('dcat-blue-1214-q4-'+g)
    hashes=json.loads((root/'SHA256SUMS.json').read_bytes())
    def raw(k):
        b=(root/(k+'.json')).read_bytes()
        assert sha(b)==hashes[k+'.json']
        return json.loads(b)
    with TemporaryDirectory() as tmp:
        p=Path(tmp)
        out=p/('row-'+str(n))
        out.mkdir()
        facts=dict(workers=raw(str(n)+'-before'),profile=GROUPS[g],host=dict(image='fixture'))
        pin=sha(canonical(facts))
        (p/'field.json').write_bytes(pack(facts))
        def write(k,data):
            (out/(k+'.json')).write_bytes(pack(data))
        for k in ['long-base0' if n==6 else 'base0',str(n)+'-observe',str(n)+'-inject']:
            write(k,raw(k))
        if n in (16,17,32):
            for k in ['base0']+[str(n)+'-'+s for s in ['observe','inject','observe-health','inject-health']]:
                write(k+'-chat',raw(k+'-chat'))
        for stage in ['observe','inject']:
            label=str(n)+'-'+stage
            for op in ['arm','close','audit','comparison','health']:
                k=label+'-'+op
                data=raw(k)
                if op in ('arm','close'):
                    for w in data:w['owner']='field-'+pin[:16]+'-'+label
                write(k,data)
        write('result',dict(complete=True,reviewed_sha=pin,qualification_granted=False))
        def sign():
            write('SHA256SUMS',{f.name:sha(f.read_bytes()) for f in out.iterdir() if f.name!='SHA256SUMS.json'})
        sign()
        assert check(p,n,pin)['status']=='REVIEW_REQUIRED'
        key=str(n)+'-inject-audit'
        write(key,raw(key)[:1])
        for reason in ['DAMAGED','WORKER_CHANGED']:
            try:check(p,n,pin)
            except ValueError as e:assert reason in str(e)
            else:raise AssertionError(reason)
            sign()
if __name__=='__main__':
    report=dict(replay={},live={},qualification_granted=False)
    for g,ids in GROUPS.items():
        report['replay'].update(replay(g))
        for i in ids:fixture(g,i)
    for label in sys.argv[1:]:report['live'][label]=live(label)
    print(len(report['replay']),[(k,v['status']) for k,v in report['live'].items()])
    (OUT/'field-return-tests17.json').write_bytes(pack(report))
