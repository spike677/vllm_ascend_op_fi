"""Run one local stage in a fresh disposable official container. No network fetches."""
import json,os,sys,subprocess as sp,traceback,time,socket,urllib.request,urllib.error
from pathlib import Path
from control import require,run,LOGITS,TP
from receipt import emit,file_sha
KIT=Path(__file__).resolve().parent

def launch(model,stage,dest):
    os.chdir(KIT)
    root=dest/stage
    root.mkdir(parents=True,exist_ok=False)
    checks,workers={},{}
    error=''
    proc=None
    def save(k,x):
        (root/(k+'.json')).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
    def call(path,data=None,timeout=300):
        request=urllib.request.Request('http://127.0.0.1:'+str(port)+path,
                data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=timeout) as response:return json.loads(response.read() or b'{}')
        except urllib.error.HTTPError as exc:
            (root/'http-error.txt').write_bytes(exc.read())
            raise
    def generate(key):
        y=call('/v1/completions',dict(model=served,prompt=[30+i%170 for i in range(64)],max_tokens=4,
                   seed=42,temperature=0,ignore_eos=True,return_token_ids=True),600)
        save(key,y)
        ids=y['choices'][0]['token_ids']
        require(len(ids)==4 and y['usage']['prompt_tokens']==64 and y['usage']['completion_tokens']==4,'INFERENCE')
        return ids
    try:
        require(os.getenv('IMAGE_ID')=={'v4':'sha256:77aea90962507771cfaf5304c926ee3f3539907eb59d37edb560177e7e7b4033',
                                        'v41':'sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c'}[model],'IMAGE_DRIFT')
        require(not sys.flags.optimize,'ASSERTIONS_REQUIRED')
        argv=['bash','start-'+model+'.sh','tools' if stage=='tools' else 'plain']
        args=sp.check_output(argv+['--print']).decode().strip('\0').split('\0')
        def arg(k):return args[args.index(k)+1]
        base=Path(arg('--model'))
        port=int(arg('--port'))
        served=arg('--served-model-name')
        idx=next(f for f in ('quant_model_weights.safetensors.index.json','model.safetensors.index.json') if (base/f).is_file())
        names=['config.json','quant_model_description.json',idx]
        meta={n:file_sha(base/n) for n in names}
        expected={'v4':('6c6cdc4a47e00e41137081429b95bd5c1cf91ba62e87309d1398431de7f4a8e1',
                        '4838a071aa32923328521f2e28c384da36f5bfa4bbada5f54d093c99d9cc5909'),
                  'v41':('43d3b2bc55626893d59275b32e04068c0fc916f5c382eb91de73bdbade9c88f7',
                         '1bc65590c213a620738477020127e99a8df5394cfec284198005df33d526178c')}
        checks['METADATA']=dict(status='CHECKING',count=3,identity=[meta[n] for n in names])
        require(tuple(meta[n] for n in names[:2])==expected[model],'CONFIG_OR_QUANT_SHA')
        if '--full' in sys.argv:
            for f in sorted(base.rglob('*')):
                if f.is_file():meta[f.relative_to(base).as_posix()]=file_sha(f)
        save('metadata',meta)
        c=json.loads((base/'config.json').read_bytes())
        t=c.get('text_config',c)
        require([t[k] for k in ('vocab_size','num_key_value_heads','n_routed_experts')]==[129280,1,256 if model=='v4' else 384],'METADATA_DRIFT')
        checks['METADATA']=dict(status='PASS',count=len(meta),identity=[meta[n] for n in names])
        if stage!='offline':
            for prior in (['offline','plain'] if stage=='tools' else ['offline']):
                require((dest/prior/'PASS').read_text()==model and json.loads((dest/prior/'metadata.json').read_bytes())==meta,'STAGE_DRIFT')
        if stage!='plain':
            wheels=sorted(KIT.glob('*.whl'))
            require(len(wheels)==4,'WHEEL_COUNT')
            with (root/'install.log').open('wb') as log:
                for prefix in ('demoncat','dcatpfi'):
                    sp.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--no-compile','--force-reinstall',
                        *map(str,[p for p in wheels if p.name.startswith(prefix)])],stdout=log,stderr=sp.STDOUT,check=True)
            if stage=='offline':
                sp.run([sys.executable,'-B','cpu_grid.py',str(root/'grid.json')],check=True,stdout=(root/'grid.log').open('w'))
                checks['WHEELS']=dict(status='PASS',count=4,cpu_cases=24)
        if stage!='offline':
            with socket.socket() as sock:sock.bind(('127.0.0.1',port))
            with (root/'service.log').open('wb') as log:
                proc=sp.Popen(argv,stdout=log,stderr=sp.STDOUT)
            for _ in range(900):
                require(proc.poll() is None,'SERVER_EXIT')
                try:call('/health',timeout=4);break
                except OSError:time.sleep(4)
            else:raise TimeoutError('START')
            require(proc.poll() is None and call('/v1/models')['data'][0]['id']==served,'SERVICE_IDENTITY')
            base_ids=generate('base')
            checks['BASE']=dict(status='PASS',count=4,tokens=base_ids)
            if stage=='tools':
                plain=json.loads((dest/'plain/base.json').read_bytes())['choices'][0]['token_ids']
                require(base_ids==plain,'PLAIN_DRIFT')
                for label,mode in [('LOGITS',LOGITS),('TP',TP)]:
                    result=run(call,save,generate,model,8,8,mode)
                    require(base_ids==result['before'],'BASELINE_DRIFT')
                    checks[label]=dict(status='PASS',count=8,before=base_ids,fault=result['fault'],after=result['after'])
                    for i,g in enumerate(result['geometry']):
                        row=workers.setdefault(i,dict(geometry=g,status='PARTIAL'))
                        row[label]=result['events'][i]
                        if label=='TP':row['status']='PASS'
    except Exception:
        error=traceback.format_exc()
        from control import first_failure
        save('first-failure',first_failure(sys.exc_info()[1]))
    finally:
        if proc is not None:
            if proc.poll() is None:proc.terminate()
            try:proc.wait(timeout=120)
            except sp.TimeoutExpired:error=error or 'STOP_TIMEOUT: stop the dedicated container'
        if error:
            for f in sorted(root.glob('*-*.json'),key=lambda x:x.stat().st_mtime_ns):
                for r in json.loads(f.read_bytes()).get('results',[]):
                    if 'rank' in r:
                        workers[r['rank']]=dict(status='INCOMPLETE',last_op=r.get('op'),state=r.get('state'),geometry=r.get('geometry'),ok=r.get('ok'))
            (root/'failure.txt').write_text(error)
            for file in ('service.log','install.log'):
                if (root/file).is_file():
                    lines=(root/file).read_text(errors='replace').splitlines()
                    first=next((i for i,l in enumerate(lines) if 'Traceback (' in l or 'ERROR' in l),None)
                    if first is not None:
                        error=error.strip().splitlines()[-1]+'\n'+'\n'.join(lines[first:first+19])
                        break
        else:(root/'PASS').write_text(model)
        emit(root,model,stage,checks,workers,error)
    return int(bool(error))

if __name__=='__main__':
    require(sys.argv[1] in ('v4','v41') and sys.argv[2] in ('offline','plain','tools'),'ARGS')
    sys.exit(launch(sys.argv[1],sys.argv[2],Path(sys.argv[3]).resolve()))
