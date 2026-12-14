"""Real blue dcat parser/CFE/registry/CLI over an isolated, local position provider."""
from multisite_1214 import prepare, wheel, launch, pack, ROOT, OUT, sys, json, sha
from discovery_1214 import make
from dcatpfi_tools.b3_public_names import INTERNAL_TO_PUBLIC, internal_name
from dcatpfi_tools.b3_registry import cfe_text

RUN="""    import subprocess
    import zipfile
    package=root/'host'
    with zipfile.ZipFile(next(root.glob('dcatpfi_b3_candidate-*.whl'))) as wh:
        wh.extractall(package)
    sys.path.insert(0,str(package))
    from dcatpfi_tools.position_control import serve,PositionControl
    from position_admin import run as recognize
    plan=json.loads(Path('plan.json').read_bytes())
    recognize(call,rpc,save,generate,plan,json.loads(Path('recipes.json').read_bytes()),facts,before)
    entry=json.loads(Path('eligible.json').read_bytes())
    controller=PositionControl(call,rpc,facts,{n:r['sites'] for n,r in entry.items()})
    def command(action):
        env=dict(os.environ,DCAT_B3_URL=base,DCAT_B3_OPERATIONS=str(root/'operations'),
                 PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE='1')
        env.pop('DCAT_CAPABILITY_DEPLOYMENT',None)
        proc=subprocess.run([sys.executable,'dcat',action+' '+spec['public']],env=env,
                            timeout=400,capture_output=True,text=True)
        save(key+'-'+action+'-process',dict(args=proc.args,stdout=proc.stdout,stderr=proc.stderr,rc=proc.returncode))
        paths=[s.split('=',1)[1] for s in proc.stdout.splitlines() if s.startswith('JSON_FILE=')]
        assert len(paths)==1,(proc.stdout,proc.stderr)
        result=json.loads(Path(paths[0]).read_bytes())
        save(key+'-'+action,result)
        assert not proc.returncode and result['exit_code']==0 and result['command']['verb']==action,result
        return [r['value']['proof'] for r in result['ranks']]
    with serve(controller) as base:
        for n,spec in entry.items():
            for i,k in enumerate(spec['sites']):
                key=n+'--'+str(i)
                save('state',dict(phase=n,site=k,index=i))
                controller.select(n,k)
                opened=command('inject')
                try:
                    fault=generate(key+'-fault')
                    status=command('query')
                finally:
                    closed=command('clean')
                after=generate(key+'-restored')
                save(key+'-outcome',dict(baseline=before,after=after,fault=fault,error=[]))
                assert before==after and all(r['restored'] for r in closed)
                assert all((w['writes'],w['reads'])==(c['writes'],c['reads']) for w,c in zip(status,closed))
                call('/health')
"""

def bundle(model,rev):
    name,files=prepare(model,rev)
    files['run_window.py']=make(model,rev,RUN)[1]['run_window.py']
    target,=[k for k in files if k.startswith('dcatpfi_b3_candidate-')]
    modules=['records','deployment_metadata','dcat_compat','b3_registry','b3_cli','b3_public_names','b3_display',
             'position_control','frozen_identity']
    additions={'dcatpfi_tools/'+k+'.py':(ROOT/'dcatpfi_tools'/(k+'.py')).read_bytes() for k in modules}
    files[target]=wheel(files[target],additions)
    files['cfe.cnf']=cfe_text().encode()
    files['dcat']=b"""from dcatpfi_tools.dcat_compat import main
import sys
raise SystemExit(main(sys.argv[1:]+['--cfe','cfe.cnf','--registry-cli','./dcatpfi-registry']))
"""
    files['dcatpfi-registry']=b"""#!/usr/bin/env python3
from dcatpfi_tools.b3_registry import main
raise SystemExit(main())
"""
    # The launcher verifies all input bytes before changing the executable bit.
    files['run_window.py']=files['run_window.py'].replace(b'    import subprocess\n    import zipfile',b"    Path('dcatpfi-registry').chmod(0o700)\n    import subprocess\n    import zipfile")
    data=json.loads((OUT/'prediction-v5-1'/'capability-records.json').read_bytes())
    entry={}
    for row in data['records']:
        if row['slot']!=model or row['stale']:continue
        n=row['mechanism']
        ok=[a['site'] for a in row['attempts'] if a['passed']]
        if not ok:continue
        public=INTERNAL_TO_PUBLIC[n]
        assert internal_name(public)==n and row['prediction']['trials']==ok
        entry[n]=dict(public=public,sites=ok,deployment=row['deployment_sha256'])
    assert len(entry)==34
    files['eligible.json']=pack(entry)
    compile(files['run_window.py'],'run_window.py','exec')
    return name,files

if __name__=='__main__':launch(*bundle(*sys.argv[1:3]))
