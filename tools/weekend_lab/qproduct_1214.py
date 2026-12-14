"""Replay the pinned Qwen4 product in a dedicated deployment via actual blue dcat/CFE."""
from v4_1214 import *
from pathlib import Path
import io,zipfile

RUN="""def run():
    import math,zipfile
    from q4_preflight import checked_refusal,weight_block
    excluded={}
    from q4_qsa_trial import verify as qsa, NAMES as QSA
    from q4_product import verify as gdn, NAMES as GDN
    modes={v:k for k,v in {**QSA,**GDN}.items()}
    package=root/'host'
    with zipfile.ZipFile('host.zip') as z:z.extractall(package)
    Path('dcatpfi-registry').chmod(0o700)
    env=dict(os.environ,DCAT_B3_URL='http://127.0.0.1:'+str(port),DCAT_B3_OPERATIONS=str(root/'operations'),
             PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE='1')
    env.pop('DCAT_CAPABILITY_DEPLOYMENT',None)
    plan=json.loads(Path('plan.json').read_bytes())
    record=json.loads(Path('installed-identity.json').read_bytes())
    for k in ('source_manifest_sha256','model_artifact_manifest_sha256','software'):
        assert plan['identity'][k]==record[k],k
    rows=control('bootstrap')
    save('identity',dict(results=rows))
    for r in rows:
        for k,spec in plan['targets'].items():
            row=r['value']['recipes'][k]
            reason=weight_block(k,row['targets'])
            if not reason and not (row['supported'] and row['composition_gate']['eligible_for_role_trial'] and row['environment']['allowed']):
                reason=row.get('reason') or 'ROLE_NOT_ELIGIBLE'
            if reason:
                excluded.setdefault(k,[]).append(dict(rank=r['rank'],reason=reason,targets=row['targets']))
                continue
            expected=spec['workers'][str(r['rank'])]
            assert row['recipe_sha256']==expected['recipe_sha256']
            assert [v['name'] for v in row['targets']]==expected['bindings'],k
    save('excluded',excluded)
    save('before-audit',audit())
    def infer(label):
        x=call('/v1/completions',json.loads(Path('request.json').read_bytes()),600)
        save(label,x)
        choice,=x['choices']
        scores=choice['logprobs']['token_logprobs']
        assert len(scores)==4 and all(math.isfinite(v) for v in scores)
        return choice
    def command(verb):
        p=sp.run([sys.executable,'dcat',verb+' '+spec['public']],env=env,timeout=670,capture_output=True,text=True)
        save(key+'-'+verb+'-process',dict(args=p.args,rc=p.returncode,stdout=p.stdout,stderr=p.stderr))
        paths=[x.split('=',1)[1] for x in p.stdout.splitlines() if x.startswith('JSON_FILE=')]
        assert len(paths)==1,(p.stdout,p.stderr)
        result=json.loads(Path(paths[0]).read_bytes())
        save(key+'-'+verb,result)
        assert result['public_name']==spec['public'] and result['command']['verb']==verb
        if result['exit_code']==4 and verb=='inject':
            assert checked_refusal(result,p.returncode),result
            return result
        assert p.returncode==0 and result['exit_code']==0,(key,verb,result.get('code'))
        return result
    infer('warm')
    before=[infer('plain'+str(i)) for i in range(3)]
    stable=before[0]==before[1]==before[2]
    failures={}
    for key,spec in sorted(plan['targets'].items(),key=lambda pair:pair[0] not in modes):
        save('state',dict(phase=key))
        if key in excluded:continue
        on=command('inject')
        if on['exit_code']:
            failures[key]=[r.get('code') for r in on['ranks']]
            save(key+'-audit',audit())
            infer(key+'-refusal-health')
            save('trial-failures',failures)
            continue
        try:
            fault=infer(key+'-fault')
            active=command('query')
        finally:
            off=command('clean')
        save(key+'-audit',audit())
        health=infer(key+'-health')
        call('/health')
        assert off['state_recovery'] and off['recovery_proven'] and off['health_check']['passed']
        save(key+'-comparison',dict(stable=stable,exact=health==before[0],text_changed=fault['text']!=before[0]['text'],
            reply_changed=fault!=before[0],technical_effect=on['verification']['output_changed'],qualification_granted=False))
        assert not stable or health==before[0]
        final=dict(ranks=[dict(w,value=w['value']['final']) for w in off['ranks']])
        for status in (active,final):
            assert sorted(w['rank'] for w in status['ranks'])==[0,1]
            for w in status['ranks']:
                v=w['value']
                assert w['ok'] and not v['failure'] and v['recipe']['name']==key
                assert v['request_count']==2 and v['targets']
                assert all(t['applied']>0 and t['consumed']>0 and not t['failed'] for t in v['targets'])
            if key in modes:(qsa if key in QSA.values() else gdn)(status,modes[key])
    save('trial-failures',failures)
    save('trial-summary',dict(complete=not failures and not excluded,
         refused=sorted(failures),excluded=sorted(excluded),qualification_granted=False))
"""

def host(names):
    sys.path.insert(0,str(ROOT))
    from dcatpfi_tools.b3_public_names import PUBLIC,INTERNAL_TO_PUBLIC
    from dcatpfi_tools import b3_registry
    from q4_product import NAMES as gdn
    from q4_qsa_trial import NAMES as qsa
    opt={n:dict(internal_name=n,internal_names=[n],source_rows=[13] if n.startswith('q4.row13.') else [],
                kind='development',group='文本',b2_old_names=[]) for n in [*gdn.values(),*qsa.values()]}
    assert not set(opt).intersection(PUBLIC)
    b3_registry.NAMES=frozenset([*PUBLIC,*opt])
    cfe=b3_registry.cfe_text().encode()
    public={n:n if n in opt else INTERNAL_TO_PUBLIC[n] for n in names}
    assert all(n in opt or PUBLIC[u]['internal_name']==n for n,u in public.items())
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        for p in ['dcatpfi_tools/__init__','fault_injection/__init__','fault_injection/b3/__init__',
                  'fault_injection/b3/environment',*['dcatpfi_tools/'+t for t in (
                  'b3_public_names','b3_registry','b3_cli','dcat_compat','records','deployment_metadata','b3_display')]]:
            raw=b'' if p.endswith('__init__') else (ROOT/(p+'.py')).read_bytes()
            if p.endswith('b3_public_names'):
                raw+=('\n# Only this dedicated development front end.\nPUBLIC.update('+repr(opt)+')\n').encode()
            compile(raw,p,'exec')
            z.writestr(zipfile.ZipInfo(p+'.py'),raw)
    return public,{'host.zip':b.getvalue(),'cfe.cnf':cfe,
        'dcat':b"from dcatpfi_tools.dcat_compat import main\nimport sys\nraise SystemExit(main(sys.argv[1:]+['--cfe','cfe.cnf','--registry-cli','./dcatpfi-registry']))\n",
        'dcatpfi-registry':b"#!/usr/bin/env python3\nfrom dcatpfi_tools.b3_registry import main\nraise SystemExit(main())\n"}


def build(model,rev):
    assert model=='q4'
    previous=BASE/'dcat-blue-q4-1212-product-qsa-r1'
    source=OUT/('q4-'+sys.argv[3]+'-bindings-v2.json') if len(sys.argv)>3 and sys.argv[3].startswith('survey-r') else OUT/'q4-survey-r4-bindings-v3.json'
    if rev=='qproduct-r4':source=OUT/'q4-survey-r4-bindings-v4.json'
    forecast=source.read_bytes()
    data=json.loads(forecast)
    assert data['identity']['bootstrap']==sha((previous/'SHA256SUMS.json').read_bytes())
    for f,h in json.loads((previous/'SHA256SUMS.json').read_bytes()).items():assert sha((previous/f).read_bytes())==h
    names=[k for k,s in data['regression'].items() if s['state']=='BINDING_OBSERVED']
    assert names
    public,files=host(names)
    targets={n:dict(public=public[n],workers={str(w['rank']):w for w in data['regression'][n]['workers']}) for n in names}
    name='dcat-blue-1214-'+model+'-'+rev
    cmd=[x.replace(previous.name,name) for x in json.loads((previous/'launch.json').read_bytes())]
    i=cmd.index('--gpu-memory-utilization')+1
    assert cmd[i]=='0.8'
    cmd[i]='0.7'
    spec=[cmd[cmd.index('--entrypoint')+2]]+cmd[cmd.index('--entrypoint')+4:]
    spec[spec.index('--worker-extension-cls')+1]='<discovery-or-product>'
    assert sha(pack(spec))==data['identity']['configuration_sha256']
    if rev!='qproduct-r1':
        # Only the discovery service ran with reduced cache space. Restore the tested
        # product deployment and repeat the full live recipe checks before a write.
        cmd[i]='0.8'
        spec[spec.index('--gpu-memory-utilization')+1]='0.8'
        data['identity']['discovery_configuration_sha256']=data['identity']['configuration_sha256']
        data['identity']['configuration_sha256']=sha(pack(spec))
        data['identity']['control']='restore prior product KV reservation, validate all bindings live'
    cmd[cmd.index('dcat.task=daily-20261209')]='dcat.task=contracts-'+name
    old=(previous/'validation.json').read_bytes()
    config=json.loads(old)
    config['recipes']={k:'text' for k in targets}
    script=(previous/'launch.sh').read_bytes()
    if rev!='qproduct-r1':
        script=b'export PYTHONFAULTHANDLER=1\n'+script
    if rev=='qproduct-r4':
        files['process17.py']=(D/'process17.py').read_bytes()
        script=b'python -B /evidence/process17.py &\n'+script
    assert script.count(sha(old).encode())==1
    files.update({'launch.sh':script.replace(sha(old).encode(),sha(pack(config)).encode()),
        'validation.json':pack(config),'launch.json':pack(cmd),'request.json':(previous/'request.json').read_bytes(),
        'p3_live_checks.py':(previous/'p3_live_checks.py').read_bytes(),
        'q4_qsa_trial.py':(D/'q4_qsa_trial.py').read_bytes(),'q4_product.py':(D/'q4_product.py').read_bytes(),
        'q4_preflight.py':(D/'q4_preflight.py').read_bytes(),
        'plan.json':pack(dict(identity=data['identity'],targets=targets,forecast_sha256=sha(forecast))),
        'run_window.py':controller(RUN)})
    return name,files,data['identity']['source_manifest_sha256']


if __name__=='__main__':launch(*build(*sys.argv[1:3]))
