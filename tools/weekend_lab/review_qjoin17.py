"""Audit new Qwen4 GBSA evidence, standalone and from the independent kit."""
from v4_1214 import BASE,OUT,json,sha,pack,sys,ROOT
from qchecks17 import validate
from q4_field17 import canonical
from pathlib import Path
import tempfile,zipfile

def review(rev):
    label='dcat-blue-1214-q4-'+rev
    p=BASE/label
    def get(k):return json.loads((p/(k+'.json')).read_bytes())
    s=get('SHA256SUMS')
    assert all(sha((p/k).read_bytes())==h for k,h in s.items())
    assert all(s[k]==v for k,v in json.loads((OUT/(label+'-input.json')).read_bytes())['files'].items())
    assert get('state')['closed']
    field=rev.startswith('qplus-')
    ids={}
    out=dict(name=label,state=get('state'),manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),rows={},qualification_granted=False)
    if field:
        sys.path.insert(0,str(OUT/'field-candidates'))
        from return_q4 import check
        h=out['zip_sha256']=get('package')['sha256']
        path=ROOT/'.codex-tmp'/('q4-plus-dev-'+h[:12]+'.zip')
        assert sha(path.read_bytes())==h
        with zipfile.ZipFile(path) as z:
            for f in z.namelist():
                if f.startswith('profiles/'+get('package')['profile']+'/'):
                    assert sha(z.read(f))==s[Path(f).name]
        fp=sha(canonical(get('field')))
    for i in ([7,26] if field else [26]):
        root='return-'+str(i)+'-' if field else ''
        r=str(i)+'-'
        if root+r+'inject-close.json' not in s:continue
        proof=dict()
        def req(k):
            reply=get(root+k)
            assert reply['usage']['prompt_tokens']==127 and reply['usage']['completion_tokens']==4
            t,=reply['choices']
            return t['token_ids']
        base=req('base0')
        assert req('base1')==req('base2')==base
        if field:
            with tempfile.TemporaryDirectory() as t:
                folder=Path(t)
                (folder/'field.json').write_bytes((p/'field.json').read_bytes())
                dst=folder/('row-'+str(i))
                dst.mkdir()
                for k in s:
                    if k.startswith(root):(dst/k[len(root):]).write_bytes((p/k).read_bytes())
                ret=check(folder,i,fp)
                assert ret['status']=='REVIEW_REQUIRED'
                proof['return']=ret
        for stage in ('observe','inject'):
            k=r+stage
            t=req(k)
            assert req(k+'-health')==base and get(root+k+'-comparison')['hit']
            if stage=='observe':assert t==base
            proof[stage]=dict(tokens=t,base=base,ranks=[])
            for op in ('arm','close','audit'):
                ranks=sorted(get(root+k+'-'+op),key=lambda w:w['rank'])
                assert [w['rank'] for w in ranks]==[0,1]
                for w in ranks:
                    assert not w.get('error') and ids.setdefault(w['rank'],w['pid'])==w['pid']
                    if op=='audit':assert w['idle']
                    if op=='close':
                        validate(i,w,stage=='inject')
                        a=next(a for a in get(root+k+'-arm') if a['rank']==w['rank'])
                        assert w['owner']==a['owner'] and w['site']==a['site']
                        proof[stage]['ranks'].append(w)
        out['rows'][i]=proof
        print(i,[w['changed'] for w in proof['inject']['ranks']],proof['inject']['tokens']!=base)
    out['complete']=len(out['rows'])==(2 if field else 1) and get('state')['phase']=='FINISHED'
    if 'failure.txt' in s:out['failure']=(p/'failure.txt').read_text()[-500:]
    (OUT/(label+'-review.json')).write_bytes(pack(out))
    print(out['state'],out['complete'])
if __name__=='__main__':review(sys.argv[1])
