"""Read immutable archives and propose, never grant, current trial targets."""
from v4_1214 import *
from collections import Counter
sys.path.insert(0,str(ROOT))
from dcatpfi_tools.position_adapter import predict
from dcatpfi_tools.b3_public_names import PUBLIC


def context(model,rev):
    p=BASE/('dcat-blue-1214-'+model+'-'+rev)
    previous=BASE/('dcat-blue-q4-1212-product-qsa-r1' if model=='q4' else 'dcat-blue-1214-idle-extended-r4')
    def read(folder,file):
        return json.loads((folder/(file+'.json')).read_bytes())
    for folder in (p,previous):
        assert read(folder,'state')['closed']
        for k,h in read(folder,'SHA256SUMS').items():
            assert sha((folder/k).read_bytes())==h,k
    facts=read(p,'census14-end')
    workers=read(previous,'identity')['results'] if model=='q4' else read(previous,'list')['ranks']
    identity=read(p,'installed-identity')
    binding={k:identity[k] for k in ('source_manifest_sha256','model_artifact_manifest_sha256','software')}
    for k,value in binding.items():assert read(previous,'installed-identity')[k]==value,k
    for f in (previous,p):
        cmd=read(f,'launch')
        spec=[cmd[cmd.index('--entrypoint')+2]]+cmd[cmd.index('--entrypoint')+4:]
        spec[spec.index('--worker-extension-cls')+1]='<discovery-or-product>'
        if f==previous:prev=spec
        else:
            if model=='q4' and rev not in ('survey-r1','survey-r2','survey-r3'):
                i=prev.index('--gpu-memory-utilization')+1
                assert prev[i]=='0.8' and spec[i]=='0.7'
                prev[i]='0.7'
            assert spec==prev
    binding.update(image=spec[0],configuration_sha256=sha(pack(spec)),archive=sha((p/'SHA256SUMS.json').read_bytes()),
                   bootstrap=sha((previous/'SHA256SUMS.json').read_bytes()))
    return facts,workers,binding,read(p,'comparison')


def make(model,rev):
    facts,workers,binding,comparison=context(model,rev)
    rules=json.loads((OUT/('adapters-q4-v2.json' if '--indexer' in sys.argv else 'adapters-q4.json')).read_bytes()) if model=='q4' else {}
    extra_rules=json.loads((OUT/'development-rules.json').read_bytes())
    result=predict(facts,workers,rules,extra_rules)
    rows=result['regression']
    for name,row in rows.items():
        row['binding_state']=row['state']
        row['path_state']='UNPROVEN'
        row['survey_only']=True
        if row['state']=='MATCHED':row['state']='BINDING_OBSERVED'
        for worker in row['workers']:
            if worker['state']=='MATCHED':worker['state']='BINDING_OBSERVED'
    counts={group:Counter(x['state'] for n,x in rows.items() if n.startswith('q4.')==extra)
            for group,extra in [('catalogue',False),('specialists',True)]}
    assert sum(counts['catalogue'].values())==67
    assert sum(counts['specialists'].values())==(7 if model=='q4' else 0)
    baseline=json.loads((OUT/'rc1-receipts.json').read_bytes())['internal']
    public={r['name']:dict(internal=n,state=rows[n]['state'],reason=rows[n]['workers'][0]['reason'])
            for n,r in baseline.items()}
    assert len(public)==65 and all(PUBLIC[k]['internal_name']==r['internal'] for k,r in public.items())
    data=dict(model=model,window=rev,identity=binding,comparison=comparison,rules=rules,development_rules=extra_rules,
              matcher=sha((ROOT/'dcatpfi_tools/position_adapter.py').read_bytes()),
              regression=rows,development=result["development"],counts=counts,rc1=public,qualification_granted=False)
    print(Counter(x['state'] for x in rows.values()),Counter(x['state'] for x in public.values()))
    print([k for k,v in public.items() if v['state']!='BINDING_OBSERVED'] if model=='q38' else [k for k,v in rows.items() if v['state']=='BINDING_OBSERVED'])
    return data


if __name__=='__main__':
    data=make(*sys.argv[1:3])
    if '--freeze' in sys.argv:
        path=OUT/(data['model']+'-'+data['window']+('-bindings-v4.json' if '--indexer' in sys.argv else '-bindings-v2.json'))
        if path.exists():assert path.read_bytes()==pack(data)
        path.write_bytes(pack(data))
        print(sha(pack(data)))
