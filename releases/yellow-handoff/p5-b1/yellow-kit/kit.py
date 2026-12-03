"""Offline Yellow handoff orchestration. Frozen product files are never edited."""
import argparse, hashlib, json, os, re, shutil, socket, subprocess, sys, time, traceback
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path

HERE=Path(__file__).resolve().parent
KEYS=('IMAGE MODEL CARDS TP4_CARDS DCAT_DIR VENV RELEASE ROOT SOCKET_ROOT PORT SERVICE_NAME MAX_MODEL_LEN '
      'MAX_BATCHED_TOKENS MAX_NUM_SEQS MEMORY_UTILIZATION CANN_ENV DRIVER DCMI NPU_SMI DCAT_SHA '
      'AUTHORITY_SOURCE EXPECT_ENVIRONMENT BLUE_SIMULATOR WINDOW_SECONDS MIN_HOME_GIB').split()


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.tmp');temp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temp.replace(p)

def config():
    c={k:os.environ['KIT_'+k] for k in KEYS}
    for k in ('MODEL','DCAT_DIR','VENV','RELEASE','ROOT','SOCKET_ROOT','CANN_ENV','DRIVER','DCMI','NPU_SMI'):
        if not Path(c[k]).is_absolute() or '\n' in c[k]:raise ValueError('KIT_ABSOLUTE_PATH_REQUIRED:'+k)
    for k in ('CARDS','TP4_CARDS'):
        if not re.fullmatch(r'\d+(,\d+)+',c[k]) or len(set(c[k].split(',')))!=len(c[k].split(',')):raise ValueError('KIT_CARD_LIST:'+k)
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{1,60}',c['SERVICE_NAME']):raise ValueError('KIT_CONTAINER_NAME')
    if not 60<=int(c['WINDOW_SECONDS'])<=7200:raise ValueError('KIT_WINDOW_MUST_BE_BOUNDED')
    if int(c['MIN_HOME_GIB'])<15:raise ValueError('KIT_HOME_MINIMUM_15_GIB')
    if c['AUTHORITY_SOURCE'] not in ('BLUE_COMBINATION','YELLOW_DEDICATED_INSTANCE'):raise ValueError('KIT_AUTHORITY_SOURCE')
    if c['BLUE_SIMULATOR'] not in ('0','1'):raise ValueError('KIT_SIMULATOR_FLAG')
    if not re.fullmatch('[a-f0-9]{64}',c['DCAT_SHA']):raise ValueError('KIT_DCAT_SHA_REQUIRED')
    return c

def require_disk(c):
    free=shutil.disk_usage('/home').free
    if free<int(c['MIN_HOME_GIB'])*1024**3:raise ValueError('HOME_FREE_BELOW_15_GIB:'+str(free))
    return free

def verify_release(c):
    r=Path(c['RELEASE']);m=json.loads((r/'manifest.json').read_bytes())
    if m.get('status')!='P5_B1_VERIFIED' or m['tag']!='blue-q38-a2-v1-p5-b1-20261203-r1':raise ValueError('KIT_WRONG_RELEASE')
    for item in m['files']:
        p=(r/item['path']).resolve()
        if not p.is_relative_to(r.resolve()) or not p.is_file() or sha(p)!=item['sha256']:raise ValueError('KIT_RELEASE_SHA:'+item['path'])
    return m

def verify_kit():
    manifest=json.loads((HERE/'kit-manifest.json').read_bytes())
    for row in manifest['files']:
        p=(HERE/row['path']).resolve()
        if not p.is_relative_to(HERE) or not p.is_file() or sha(p)!=row['sha256']:
            raise ValueError('KIT_FILE_CHANGED:'+row['path'])
    return sha(HERE/'kit-manifest.json')

class Context:
    def __init__(self,c,*,persist=True):
        self.c=c;self.root=Path(c['ROOT']);self.root.mkdir(parents=True,exist_ok=True)
        self.raw=self.root/'raw';self.raw.mkdir(exist_ok=True)
        self.state_path=self.root/'kit-state.json'
        identity=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
        self.state=json.loads(self.state_path.read_bytes()) if self.state_path.exists() else dict(schema='dcat.yellow.kit.state.v1',config=c,config_sha256=identity,steps={},commands=0,created_at=now())
        if self.state['config_sha256']!=identity:raise ValueError('KIT_CONFIG_CHANGED_USE_NEW_ROOT')
        if 'report' not in self.state:self.state['report']=str(self.root/('yellow-report-'+time.strftime('%Y%m%d-%H%M%S')+'.txt'))
        if persist:self.persist()
    def persist(self):self.state['updated_at']=now();save(self.state_path,self.state)
    def report(self,text):
        with Path(self.state['report']).open('a',encoding='utf8') as f:f.write(now()+' '+text+'\n')
        print(text,flush=True)
    def command(self,argv,*,expected=(0,),env=None,timeout=600,label='command'):
        i=self.state['commands'];self.state['commands']+=1;self.persist()
        p=subprocess.run([str(x) for x in argv],capture_output=True,env=env,timeout=timeout)
        out=self.raw/(str(i)+'-'+label+'.stdout');err=out.with_suffix('.stderr');out.write_bytes(p.stdout);err.write_bytes(p.stderr)
        entry=dict(argv=[str(x) for x in argv],exit_code=p.returncode,stdout=str(out),stdout_sha256=sha(out),stderr=str(err),stderr_sha256=sha(err))
        save(self.raw/(str(i)+'-'+label+'.json'),entry)
        self.report(label+': exit='+str(p.returncode)+' stdout_sha256='+entry['stdout_sha256']+' stderr_sha256='+entry['stderr_sha256'])
        if expected is not None and p.returncode not in expected:raise RuntimeError('KIT_COMMAND_FAILED:'+label+':'+str(p.returncode)+':'+(p.stdout+p.stderr).decode(errors='replace')[-1200:])
        return p,entry

def now():return datetime.now(timezone.utc).isoformat()

def host_setup(ctx):
    c=ctx.c;release=Path(c['RELEASE']);verify_release(c)
    entry=Path(c['DCAT_DIR'])/'dcat';existing=entry.with_name('cfe.cnf')
    if sha(entry)!=c['DCAT_SHA']:raise ValueError('KIT_DCAT_SHA_MISMATCH')
    if c['BLUE_SIMULATOR']=='0' and c['DCAT_SHA']!='8a4d7145a3019d1dbada804cb5dcaaf10298230c5db6b61446bab73cc0b3a5c8':raise ValueError('KIT_YELLOW_PATCHED_ELF_REQUIRED')
    if not existing.is_file():raise ValueError('KIT_ORIGINAL_CFE_REQUIRED')
    backup=ctx.root/'backup';backup.mkdir(exist_ok=False)
    shutil.copyfile(existing,backup/'cfe.cnf');ctx.state['original_cfe_sha256']=sha(existing);ctx.persist()
    addition=HERE/'expected/registered.cfe'
    common=[sys.executable,release/'tools/merge_cfe.py','--existing',existing,'--addition',addition]
    ctx.command(common+['--check'],label='cfe-check')
    merged=ctx.root/'merged-cfe.cnf';ctx.command(common+['--output',merged],label='cfe-merge')
    venv=Path(c['VENV']);ctx.state['venv_created']=not venv.exists();ctx.persist()
    if not venv.exists():ctx.command([sys.executable,'-m','venv',venv],label='create-venv')
    python=venv/'bin/python';ctx.command([python,'-c','import sys;assert sys.version_info >= (3,10)'],label='venv-version')
    wheels=sorted((release/'candidate/wheels').glob('*.whl'))+sorted((release/'optional').glob('*.whl'))
    if len(wheels)!=4:raise ValueError('KIT_FOUR_WHEELS_REQUIRED')
    wrapper=entry.with_name('dcatpfi-registry')
    ctx.state['wrapper_existed']=wrapper.exists()
    if wrapper.exists():shutil.copyfile(wrapper,backup/'dcatpfi-registry');ctx.state['wrapper_sha256']=sha(wrapper)
    ctx.persist()
    ctx.command([python,'-m','pip','install','--no-index','--no-deps','--force-reinstall',*wheels],label='host-wheel-install')
    shutil.copyfile(release/'host-entry/dcatpfi-registry',wrapper);wrapper.chmod(0o755)
    shutil.copyfile(merged,existing);ctx.state['merged_cfe_sha256']=sha(existing);ctx.state['installed_wrapper_sha256']=sha(wrapper);ctx.persist()
    ctx.report('host_setup passed; original_cfe_sha256='+ctx.state['original_cfe_sha256']+' merged_cfe_sha256='+ctx.state['merged_cfe_sha256'])

def runtime_paths():
    return ['/opt/dcat-kit-site','/release/reference-host','/kit','/source',
        '/source/experiments/q38_a2_full_20261201','/source/experiments/worker_core_v11_20261118',
        '/source/experiments/blue_rows14_40_38_20261201','/source/experiments/blue_rows28_6_8_20261201','/source/tools']

def startup_budget(c):
    # Includes loading plus per-item live capability checks, not just /health.
    # The outer window controller still bounds the entire run and cleanup.
    return min(2400, max(1, int(c['WINDOW_SECONDS'])-120))

def start_service(ctx):
    c=ctx.c;free=require_disk(c);verify_release(c)
    if ctx.state['steps'].get('host_setup',{}).get('status')!='PASSED':raise ValueError('KIT_HOST_SETUP_REQUIRED')
    name=c['SERVICE_NAME'];p,_=ctx.command(['docker','inspect',name],expected=None,label='existing-container')
    if p.returncode==0:raise ValueError('KIT_CONTAINER_ALREADY_EXISTS_USE_ROLLBACK')
    from kit_native_runtime import prepare
    image,runtime_mounts=prepare(ctx)
    sockets=Path(c['SOCKET_ROOT']);sockets.mkdir(parents=True,exist_ok=True);sockets.chmod(0o700)
    if any(sockets.iterdir()):raise ValueError('KIT_SOCKET_DIRECTORY_NOT_EMPTY')
    evidence=ctx.root/'service';evidence.mkdir(exist_ok=False)
    release=Path(c['RELEASE']);vendor=ctx.root/'vendor';shutil.copytree(HERE/'vendor',vendor)
    shutil.copytree(release/'native',vendor/'native')
    shutil.copytree(release/'candidate',vendor/'installed-candidate')
    shutil.copyfile(release/'reports/b1-f3268027-provenance.json',vendor/'release-provenance.json')
    env=dict(KIT_TRUSTED_DEDICATED='1',KIT_PHYSICAL_CARDS=json.dumps([int(x) for x in c['CARDS'].split(',')]),
        KIT_AUTHORITY_SOURCE=c['AUTHORITY_SOURCE'],KIT_REGISTRY_SHA=sha(release/'registration/formal-registry.json'),
        KIT_SOCKET_ROOT=c['SOCKET_ROOT'],KIT_WINDOW_SECONDS=c['WINDOW_SECONDS'],KIT_PORT=c['PORT'],
        KIT_MAX_MODEL_LEN=c['MAX_MODEL_LEN'],KIT_MAX_BATCHED_TOKENS=c['MAX_BATCHED_TOKENS'],KIT_MAX_NUM_SEQS=c['MAX_NUM_SEQS'],
        KIT_MEMORY_UTILIZATION=c['MEMORY_UTILIZATION'],PYTHONPATH=':'.join(runtime_paths()),PYTHONDONTWRITEBYTECODE='1',
        VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_ALLOW_INSECURE_SERIALIZATION='1',VLLM_HOST_IP='127.0.0.1',GLOO_SOCKET_IFNAME='lo',
        HCCL_CONNECT_TIMEOUT='120',HCCL_EXEC_TIMEOUT='120',OMP_NUM_THREADS='4',TASK_QUEUE_ENABLE='0',VLLM_SERVER_DEV_MODE='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    script='set -eu\nsource '+c['CANN_ENV']+'\nunset ASCEND_RT_VISIBLE_DEVICES\n'
    script+='python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-kit-site /release/candidate/wheels/*.whl /release/optional/*.whl\n'
    script+='export DCAT_INSTALLED_SITE=/opt/dcat-kit-site\npython /source/tools/check_q38_candidate_install.py --site /opt/dcat-kit-site --candidate /source/installed-candidate --output /evidence/install.json\nexec python /kit/kit_probe.py\n'
    (ctx.root/'container.sh').write_text(script)
    argv=['docker','run','-d','--runtime','runc','--name',name,'--label','dcat.task=yellow-kit','--label','dcat.kit.root='+str(ctx.root),'--network','none','--cpus','12','--memory','64g','--shm-size','4g']
    for dev in ['davinci'+x for x in c['CARDS'].split(',')]+['davinci_manager','devmm_svm','hisi_hdc']:argv+=['--device','/dev/'+dev]
    mounts=[(release,'/release','ro'),(HERE,'/kit','ro'),(vendor,'/source','ro'),(c['MODEL'],'/model','ro'),(evidence,'/evidence','rw'),
        (ctx.root/'container.sh','/container.sh','ro'),(sockets,sockets,'rw'),(c['DRIVER'],'/usr/local/Ascend/driver','ro'),
        (c['DCMI'],'/usr/local/dcmi','ro'),(c['NPU_SMI'],'/usr/local/bin/npu-smi','ro'),('/dev/null','/etc/ld.so.preload','ro')]
    for src,dest,mode in mounts+runtime_mounts:argv+=['-v',str(src)+':'+str(dest)+':'+mode]
    for k,v in env.items():argv+=['-e',k+'='+v]
    argv+=['--entrypoint','bash',image,'/container.sh']
    p,_=ctx.command(argv,label='start-container');ctx.state.update(container_id=p.stdout.decode().strip(),home_free_before=free,window_started=now());ctx.persist()
    watch_env=dict(os.environ,**{'KIT_'+k:v for k,v in c.items()})
    watcher=subprocess.Popen([sys.executable,str(HERE/'kit.py'),'watch','--window-root',str(ctx.root)],env=watch_env,stdout=(ctx.root/'watch.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
    ctx.state['watch_pid']=watcher.pid;ctx.persist()
    ctx.report('startup budget seconds='+str(startup_budget(c))+'; live capability checks are required before ready')
    deadline=time.monotonic()+startup_budget(c)
    while not (evidence/'ready.json').exists():
        status=evidence/'service.json'
        if status.exists() and json.loads(status.read_bytes()).get('status')=='FAILED':raise ValueError('KIT_START_FAILED:'+json.loads(status.read_bytes())['error'][-2500:])
        p=subprocess.run(['docker','inspect','-f','{{.State.Running}}',name],capture_output=True)
        if p.returncode or p.stdout.strip()!=b'true':raise ValueError('KIT_CONTAINER_EXITED')
        if time.monotonic()>deadline:raise TimeoutError('KIT_READY_TIMEOUT')
        time.sleep(2)
    ready=json.loads((evidence/'ready.json').read_bytes());ctx.state['ready']=str(evidence/'ready.json');ctx.persist()
    ctx.report('服务就绪 '+json.dumps(dict(environment=ready['environment_status'],sockets=ready['product_sockets']),ensure_ascii=False))

def owned_container(ctx):
    name=ctx.c['SERVICE_NAME'];p=subprocess.run(['docker','inspect',name],capture_output=True)
    if p.returncode:return None
    row=json.loads(p.stdout)[0];labels=row['Config'].get('Labels') or {}
    if row['Id']!=ctx.state.get('container_id') or labels.get('dcat.kit.root')!=str(ctx.root) or labels.get('dcat.task')!='yellow-kit':
        raise ValueError('KIT_FOREIGN_CONTAINER_PRESERVED')
    return row

def rollback(ctx):
    container=owned_container(ctx)
    if container and container['State']['Running']:
        ready=load_ready(ctx,required=False)
        if ready:
            for name in ready['capabilities']:
                p,_=cli(ctx,'query '+name,name,expected=None)
                if p.returncode==0:cli(ctx,'clean '+name,name)
            audit=http_call(ctx,'GET','/audit');validate_audit(audit)
            save(ctx.root/'service/host-complete.json',dict(status='PASSED',kind='KIT_ROLLBACK',audit=audit))
            deadline=time.monotonic()+60
            while time.monotonic()<deadline:
                if not owned_container(ctx)['State']['Running']:break
                time.sleep(1)
        (ctx.root/'release').write_text(now())
        ctx.command(['docker','stop','--time','45',ctx.c['SERVICE_NAME']],label='stop-container')
    else:(ctx.root/'release').write_text(now())
    backup=ctx.root/'backup';cfe=Path(ctx.c['DCAT_DIR'])/'cfe.cnf'
    if (backup/'cfe.cnf').exists():
        if cfe.exists() and sha(cfe) not in (ctx.state['original_cfe_sha256'],ctx.state.get('merged_cfe_sha256')):raise ValueError('KIT_CFE_CHANGED_BY_OTHER_OWNER_PRESERVED')
        shutil.copyfile(backup/'cfe.cnf',cfe)
        if sha(cfe)!=ctx.state['original_cfe_sha256']:raise ValueError('KIT_CFE_RESTORE_SHA')
    wrapper=Path(ctx.c['DCAT_DIR'])/'dcatpfi-registry'
    if (backup/'dcatpfi-registry').exists():
        if sha(wrapper)!=ctx.state.get('installed_wrapper_sha256'):raise ValueError('KIT_WRAPPER_CHANGED_BY_OTHER_OWNER')
        shutil.copyfile(backup/'dcatpfi-registry',wrapper);wrapper.chmod(0o755)
    ctx.state['rollback_complete']=True;ctx.persist();ctx.report('rollback completed; original CFE SHA restored; originals, venv and stopped container retained')

def load_ready(ctx,required=True):
    p=ctx.root/'service/ready.json'
    if not p.exists():
        if required:raise ValueError('KIT_SERVICE_NOT_READY')
        return None
    return json.loads(p.read_bytes())

def cli(ctx,command,name=None,expected=(0,)):
    env=dict(os.environ,DCATPFI_VENV=ctx.c['VENV'],DCAT_REFERENCE_HOST=ctx.c['RELEASE']+'/reference-host',
        PATH=ctx.c['DCAT_DIR']+':'+ctx.c['VENV']+'/bin:'+os.environ['PATH'],DCAT_L3=str(ctx.root/'service/frontend-l3.json'),DEMONCAT_RUNTIME_DIR=str(ctx.root/'frontend-runtime'))
    env.pop('PYTHONPATH',None);env.pop('DCAT_SESSION',None);env.pop('DCAT_SOCKET',None)
    if name:env['DCAT_SOCKET']=load_ready(ctx)['product_sockets'][name]
    return ctx.command([Path(ctx.c['DCAT_DIR'])/'dcat',command],expected=expected,env=env,label='dcat')

def http_call(ctx,method,path,payload=None):
    class Conn(HTTPConnection):
        def connect(self):
            self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.settimeout(600);self.sock.connect(ctx.c['SOCKET_ROOT']+'/inference.sock')
    c=Conn('localhost',timeout=600)
    try:
        c.request(method,path,body=json.dumps(payload).encode() if payload is not None else None,headers={'Content-Type':'application/json'})
        r=c.getresponse();raw=r.read();p=ctx.raw/('http-'+str(time.time_ns())+'.json');p.write_bytes(raw)
        ctx.report('HTTP '+str(r.status)+' '+path+' sha256='+sha(p))
        if r.status!=200:raise RuntimeError('KIT_HTTP_FAILED:'+raw.decode()[-1600:])
        return json.loads(raw)
    finally:c.close()

def validate_audit(value):
    rows=value['ranks']
    if sorted(r['rank'] for r in rows)!=[0,1] or any(r[k]!=0 for r in rows for k in ('leases','owners','bindings','wrappers')):raise ValueError('KIT_AUDIT_NONZERO_OR_MISSING_RANK')
    if sorted(r.get('rank',-1) for r in value['formal'])!=[0,1] or any(r.get('permit_present')is not False for r in value['formal']):raise ValueError('KIT_UNEXPECTED_PERMIT_OR_MISSING_RANK')

def watch(ctx):
    deadline=time.monotonic()+int(ctx.c['WINDOW_SECONDS'])
    while not (ctx.root/'release').exists() and time.monotonic()<deadline:time.sleep(2)
    row=owned_container(ctx)
    if row and row['State']['Running']:
        # On operator release or timeout no further requests are accepted.
        subprocess.run(['docker','stop','--time','45',ctx.c['SERVICE_NAME']],timeout=60,check=True)
    save(ctx.root/'window-ended.json',dict(ended_at=now(),reason='release' if (ctx.root/'release').exists() else 'timeout',originals_preserved=True))

def dry_run(ctx,action):
    verify_release(ctx.c)
    if sha(Path(ctx.c['DCAT_DIR'])/'dcat')!=ctx.c['DCAT_SHA']:raise ValueError('KIT_DCAT_SHA_MISMATCH')
    for p in HERE.glob('*.sh'):subprocess.run(['sh','-n',str(p)],check=True)
    for p in HERE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    ctx.report('DRY_RUN '+action+': syntax/config/release paths and SHA checked; no NPU, no injection, no service started')

def main():
    p=argparse.ArgumentParser();p.add_argument('action');p.add_argument('--dry-run',action='store_true');p.add_argument('--window-root');a=p.parse_args()
    kit_sha=verify_kit();c=config();ctx=Context(c,persist=a.action!='watch')
    if a.window_root is not None and Path(a.window_root).resolve()!=ctx.root.resolve():raise ValueError('KIT_WATCH_ROOT_MISMATCH')
    if ctx.state.get('kit_sha256',kit_sha)!=kit_sha:raise ValueError('KIT_CHANGED_USE_NEW_ROOT')
    ctx.state['kit_sha256']=kit_sha
    if a.dry_run:return dry_run(ctx,a.action)
    if a.action=='watch':return watch(ctx)
    if ctx.state['steps'].get(a.action,{}).get('status')=='PASSED':
        for relative,digest in ctx.state['steps'][a.action].get('evidence',{}).items():
            if sha(ctx.root/relative)!=digest:raise ValueError('KIT_COMPLETED_EVIDENCE_CHANGED:'+relative)
        ctx.report('SKIP already completed '+a.action);return
    try:
        originals={p for p in ctx.raw.iterdir() if p.is_file()}
        ctx.state['steps'][a.action]=dict(status='RUNNING',started_at=now());ctx.persist()
        if a.action=='host_setup':host_setup(ctx)
        elif a.action=='start_service':start_service(ctx)
        elif a.action=='rollback':rollback(ctx)
        else:
            from kit_tests import run
            run(ctx,a.action)
        evidence={p.relative_to(ctx.root).as_posix():sha(p) for p in ctx.raw.iterdir() if p.is_file() and p not in originals}
        ctx.state['steps'][a.action].update(status='PASSED',ended_at=now(),evidence=evidence);ctx.persist();ctx.report(a.action+' PASSED')
    except BaseException as error:
        ctx.state['steps'][a.action].update(status='FAILED',ended_at=now(),reason=str(error));ctx.persist()
        ctx.report(a.action+' FAILED '+repr(error));(ctx.raw/(a.action+'-traceback.txt')).write_text(traceback.format_exc());raise


if __name__=='__main__':main()
