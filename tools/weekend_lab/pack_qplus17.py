"""Versioned Qwen4 field candidate. Retain the seven previously replayed profiles byte for byte."""
from pack_field17 import ROOT,D,BASE,OUT,json,sys,io,zipfile,sha,pack,series,profile as previous
from qvision_1214 import replace
from qdest_1214 import build as experiment

GROUP='qjoin-r1'
def profile():
    _,trial,_=experiment('q4','qdest-r1')
    plan=json.loads(trial['qkv-site.json'])
    plan.update(rows=[7,26],intervention='layer3 MLP prefill or GBSA decode')
    files=previous('qfollow-r3')
    for k in ('qspec17.py','qdest17.py','request.json'):files[k]=trial[k]
    for k in ('qmlp17.py','qchecks17.py'):files[k]=(D/k).read_bytes()
    s=trial['qkv17.py'].decode()
    s=replace(s,"            r.update(site=site,weight=", """            if mode==7:
                import qmlp17
                qmlp17.targets(self.model_runner.model)
                site=qmlp17.SITE
            r.update(site=site,weight=""")
    s=replace(s,"            if mode==26:\n                import qdest17","""            if mode==7:
                qmlp17.install(self.model_runner.model,ev,pins,action=='inject')
            elif mode==26:
                import qdest17""")
    files['qkv17.py']=replace(s,"Path('/evidence/base0.json')","Path(f'/evidence/row-{int(mode)}/base0.json')").encode()
    args=json.loads(files['arguments.json'])
    args[args.index('--port')+1]='19677'
    files.update({'qkv-site.json':pack(plan),'arguments.json':pack(args)})
    code=trial['run_window.py'].decode()
    code=replace(code,"            own=[w for w in end", """            from qchecks17 import validate
            for w in end:validate(mode,w,stage=='inject')
            own=[w for w in end""")
    files['series.py']=series(code)
    files.pop('checksums.json')
    for n,b in files.items():
        if n.endswith('.py'):compile(b,n,'exec')
    files['checksums.json']=pack({k:sha(b) for k,b in files.items()})
    return files

def build():
    path=OUT/'field-candidates/q4-field-dev-abe06137c1f5.zip'
    assert sha(path.read_bytes())=='abe06137c1f597b4fa85cc87dfc30c8f11e572ed502550a4e7b2ace2bcee16c6'
    with zipfile.ZipFile(path) as z:entries={k:z.read(k) for k in z.namelist()}
    for k,v in profile().items():entries[f'profiles/{GROUP}/'+k]=v
    rows=json.loads(entries['rows.json'])
    rows[6].update(profile=GROUP,reason='仅第 3 层 MLP 至第 4 层残差，独立于原 40 层产品回执')
    rows[25].update(profile=GROUP,alternative_profile='qfollow-r3',
        conformance='单步 GBSA 输出目的区替换',reason='未复现历史 FIA 内部越界',next='核对实际分派及后继读取')
    assert len(rows)==41 and sum(bool(r['profile']) for r in rows)==29
    for r in rows:
        if r['profile']:
            assert r['row'] in json.loads(entries['profiles/'+r['profile']+'/qkv-site.json'])['rows']
    entries['rows.json']=pack(rows)
    entries['SHA256SUMS']=''.join(sha(entries[k])+'  '+k+'\n' for k in sorted(entries) if k!='SHA256SUMS').encode()
    result=io.BytesIO()
    with zipfile.ZipFile(result,'w') as z:
        for k in sorted(entries):z.writestr(zipfile.ZipInfo(k),entries[k],compress_type=zipfile.ZIP_DEFLATED)
    return result.getvalue()

if __name__=='__main__':
    b=build()
    path=ROOT/'.codex-tmp'/('q4-plus-dev-'+sha(b)[:12]+'.zip')
    if not path.exists():
        with path.open('xb') as f:f.write(b)
    assert path.read_bytes()==b
    print(path.name,len(b),sha(b))
