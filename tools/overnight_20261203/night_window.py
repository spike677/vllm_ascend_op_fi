"""One <=7000s night window. Frozen demo/kit files are only read."""
import argparse,hashlib,json,os,re,shutil,signal,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
from range_evidence import invalid_batch_attempt

ROOT=Path('/home/dcat-overnight-20261203')
IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)

def isolate(window,name):
    end=time.monotonic()+7000
    with (window/'isolation.jsonl').open('a') as f:
        def record(**v):f.write(json.dumps(dict(time=now(),**v))+'\n');f.flush()
        record(event='start',cards=[2,5],seconds=7000)
        try:
            while time.monotonic()<end and not (window/'release').exists() and not (ROOT/'STOP').exists():
                ids=subprocess.check_output(['docker','ps','-q'],text=True,timeout=20).split()
                rows=json.loads(subprocess.check_output(['docker','inspect',*ids],timeout=20)) if ids else []
                for r in rows:
                    labels=r['Config'].get('Labels') or {}
                    if r['Name']=='/'+name and labels.get('dcat.kit.root')==str(window):continue
                    cards={int(m[1]) for d in r['HostConfig'].get('Devices') or [] if (m:=re.fullmatch('/dev/davinci([0-9]+)',d['PathOnHost']))}
                    if cards and cards<={2,5}:
                        try:
                            p=subprocess.run(['docker','stop','--time','10',r['Id']],capture_output=True,timeout=30)
                            record(event='stop',name=r['Name'],id=r['Id'],cards=sorted(cards),exit_code=p.returncode)
                        except subprocess.TimeoutExpired:record(event='stop_timeout',id=r['Id'])
                if not (window/'isolation-ready').exists():(window/'isolation-ready').write_text(now())
                time.sleep(3)
        finally:record(event='end',dispatch_configuration_changed=False)

def run(window,kind,profile,source):
    if window.parent!=ROOT or source.parent!=ROOT:raise ValueError('NIGHT_PATH_NOT_ALLOWED')
    if (ROOT/'STOP').exists():raise ValueError('OWNER_REQUESTED_STOP')
    free=shutil.disk_usage('/home').free
    if free<15*1024**3:raise ValueError('HOME_FREE_BELOW_15_GIB')
    window.mkdir(exist_ok=False);name='dcat-'+window.name;kit=ROOT/'kit-r5';release=ROOT/'release'
    sys.path.insert(0,str(kit))
    from kit import Context,verify_release,runtime_paths
    from kit_native_runtime import prepare
    c={}
    for line in (kit/'yellow-86.env').read_text().splitlines():
        if line.startswith('KIT_') and '=' in line:k,v=line.split('=',1);c[k[4:]]=v
    c.update(ROOT=str(window),RELEASE=str(release),IMAGE=IMAGE,MIN_HOME_GIB='15',SERVICE_NAME=name,
        MODEL='/home/models/Eco-Tech/Qwen3.8-27B-w8a8',CARDS='2,5',WINDOW_SECONDS='7000')
    if kind in ('v2-readonly','v2-development'):c['MODEL']='/home/haoran/models/DeepSeek-V2-Lite-W8A8'
    ctx=Context(c);verify_release(c);image,mapped=prepare(ctx)
    vendor=window/'vendor';shutil.copytree(kit/'vendor',vendor)
    shutil.copytree(release/'native',vendor/'native');shutil.copytree(release/'candidate',vendor/'installed-candidate')
    shutil.copyfile(release/'reports/b1-f3268027-provenance.json',vendor/'release-provenance.json')
    evidence=window/'service';evidence.mkdir();sockets=window/'sockets';sockets.mkdir()
    manifest={p.name:sha(p) for p in sorted(source.glob('*.py'))};save(window/'tool-manifest.json',manifest)
    summary=dict(schema='dcat.night.window.v1',kind=kind,profile=profile,status='PREPARING',started_at=now(),home_free_before=free,
        tool_manifest_sha256=sha(window/'tool-manifest.json'),product_manifest_sha256=sha(release/'manifest.json'),steps=[])
    save(window/'window.json',summary)
    ledger=json.loads((ROOT/'windows.json').read_bytes());row=dict(root=str(window),container=name,controller_pid=os.getpid(),controller_pid_marker='night_window.py',started_at=now())
    ledger['windows'].append(row);save(ROOT/'windows.json',ledger)
    mon=None;deadline=time.monotonic()+6800;current={}
    try:
        mon=subprocess.Popen([sys.executable,__file__,'monitor','--root',str(window)],start_new_session=True)
        row.update(monitor_pid=mon.pid,monitor_pid_marker='night_window.py');save(ROOT/'windows.json',ledger)
        while not (window/'isolation-ready').exists():
            if mon.poll() is not None or time.monotonic()>deadline:raise ValueError('NIGHT_ISOLATION_NOT_READY')
            time.sleep(1)
        completed=[]
        for previous in ledger['windows']:
            result=Path(previous['root'])/'service/range-summary.json'
            if result.exists():
                completed.extend([r['mechanism'],r['scenario']] for r in json.loads(result.read_bytes())['items'] if 'scenario' in r and not invalid_batch_attempt(previous['root'],r))
        env=dict(NIGHT_COMPLETED_CASES=json.dumps(completed),KIT_TRUSTED_DEDICATED='1',KIT_PHYSICAL_CARDS='[2,5]',KIT_AUTHORITY_SOURCE='BLUE_COMBINATION',
            KIT_REGISTRY_SHA=sha(release/'registration/formal-registry.json'),KIT_SOCKET_ROOT='/night-sockets',KIT_WINDOW_SECONDS='7000',KIT_PORT='18937',
            KIT_MAX_MODEL_LEN='8192',KIT_MAX_BATCHED_TOKENS='1024',KIT_MAX_NUM_SEQS='8' if profile=='b8' else '2',KIT_MEMORY_UTILIZATION='0.8',
            NIGHT_PROFILE=profile,NIGHT_KIND=kind,DCAT_NIGHT_READONLY='1' if kind.endswith('readonly') else '0',
            PYTHONPATH=':'.join(['/night']+runtime_paths()),PYTHONDONTWRITEBYTECODE='1',
            VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_ALLOW_INSECURE_SERIALIZATION='1',VLLM_HOST_IP='127.0.0.1',GLOO_SOCKET_IFNAME='lo',
            HCCL_CONNECT_TIMEOUT='120',HCCL_EXEC_TIMEOUT='120',OMP_NUM_THREADS='4',TASK_QUEUE_ENABLE='0',VLLM_SERVER_DEV_MODE='1',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
            BLUE_HCCL_AUDIT_DIR='/evidence',DCAT_ROW38_EVIDENCE='/evidence')
        if kind=='v2-development':env['DCAT_NIGHT_V2_DEVELOPMENT']='1'
        script='set -eu\nsource '+c['CANN_ENV']+'\nunset ASCEND_RT_VISIBLE_DEVICES\n'
        if profile=='communication' and kind=='range':
            env.update(BLUE_NATIVE_LIBRARY='/source/native/libblue_hccl_quant.so',BLUE_NATIVE_SHA256=sha(release/'native/libblue_hccl_quant.so'))
        script+='python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-kit-site /release/candidate/wheels/*.whl /release/optional/*.whl\n'
        script+='export DCAT_INSTALLED_SITE=/opt/dcat-kit-site\npython /source/tools/check_q38_candidate_install.py --site /opt/dcat-kit-site --candidate /source/installed-candidate --output /evidence/install.json\n'
        if profile=='communication' and kind=='range':script+='export LD_PRELOAD=/source/native/libhccl_observe.so:/source/native/libblue_hccl_quant.so\n'
        entry={'range':'range_probe.py','qwen-readonly':'readonly_probe.py','v2-readonly':'readonly_probe.py','v2-development':'v2_development_probe.py'}[kind]
        script+='exec python /night/'+entry+'\n'
        (window/'container.sh').write_text(script)
        label='range' if kind=='range' else 'development' if kind=='v2-development' else 'readonly'
        argv=['docker','run','-d','--runtime','runc','--name',name,'--label','dcat.task=night-'+label,
            '--label','dcat.kit.root='+str(window),'--network','none','--cpus','12','--memory','64g','--shm-size','4g']
        for dev in ('davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc'):argv+=['--device','/dev/'+dev]
        mounts=[(release,'/release','ro'),(kit,'/kit','ro'),(source,'/night','ro'),(vendor,'/source','ro'),(c['MODEL'],'/model','ro'),(evidence,'/evidence','rw'),
            (sockets,'/night-sockets','rw'),(window/'container.sh','/container.sh','ro'),(c['DRIVER'],'/usr/local/Ascend/driver','ro'),
            (c['DCMI'],'/usr/local/dcmi','ro'),(c['NPU_SMI'],'/usr/local/bin/npu-smi','ro'),('/dev/null','/etc/ld.so.preload','ro')]
        if kind=='v2-development':
            approval=ROOT/'v2-development-approval'
            if not (approval/'plan.json').is_file() or not (approval/'readonly-survey.json').is_file():
                raise ValueError('V2_READONLY_APPROVAL_NOT_READY')
            # Refuse to start a kind which the owner's stop tool cannot release.
            if "'night-development'" not in (ROOT/'release_cards.py').read_text():
                raise ValueError('V2_STOP_TOOL_NOT_UPDATED')
            mounts.append((approval,'/night-approval','ro'))
        for src,dst,mode in mounts+mapped:argv+=['-v',str(src)+':'+str(dst)+':'+mode]
        for k,v in env.items():argv+=['-e',k+'='+v]
        argv+=['--entrypoint','bash',image,'/container.sh'];save(window/'launch.json',dict(argv=argv,model_readonly=True))
        p=subprocess.run(argv,capture_output=True,timeout=60,check=True);summary.update(status='RUNNING',container_id=p.stdout.decode().strip());save(window/'window.json',summary)
        previous=None
        while True:
            if (ROOT/'STOP').exists() or (window/'release').exists():raise ValueError('OWNER_RELEASE_REQUESTED')
            inspected=json.loads(subprocess.check_output(['docker','inspect',name],timeout=30))[0]
            service=evidence/'service.json'
            if service.exists():
                current=json.loads(service.read_bytes())
                key=(current.get('status'),len(current.get('range_result',{}).get('items',[])))
                if key!=previous:summary['service_status']=current.get('status');summary['steps'].append(dict(time=now(),service_status=key[0]));save(window/'window.json',summary);previous=key
            if not inspected['State']['Running']:break
            if time.monotonic()>deadline:raise TimeoutError('NIGHT_WINDOW_DEADLINE')
            time.sleep(5)
        summary['container_state']=inspected['State'];summary['status']='PASSED' if inspected['State']['ExitCode']==0 and current.get('status')=='PASSED' else 'FAILED'
        if kind=='v2-development' and inspected['State']['ExitCode']==0 and current.get('status')=='DEVELOPMENT_COMPLETE_PENDING_REVIEW':
            summary['status']='COLLECTED_PENDING_REVIEW'
    except BaseException as error:summary.update(status='FAILED',error=repr(error),traceback=traceback.format_exc())
    finally:
        (window/'release').write_text(now())
        if mon:
            try:mon.wait(timeout=40)
            except subprocess.TimeoutExpired:mon.terminate();mon.wait(timeout=10)
        p=subprocess.run(['docker','inspect',name],capture_output=True)
        if p.returncode==0:
            inspected=json.loads(p.stdout)[0]
            if (inspected['Config'].get('Labels') or {}).get('dcat.kit.root')==str(window) and inspected['State']['Running']:
                subprocess.run(['docker','stop','--time','30',name],timeout=45)
            with (window/'docker.log').open('wb') as f:subprocess.run(['docker','logs',name],stdout=f,stderr=subprocess.STDOUT,timeout=30)
        summary.update(ended_at=now(),isolation_removed=True,originals_preserved=True);save(window/'window.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','monitor']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--kind',choices=['range','qwen-readonly','v2-readonly','v2-development']);p.add_argument('--profile',choices=['text','vision','b8','8k','communication']);p.add_argument('--source',type=Path)
    a=p.parse_args()
    if a.action=='monitor':isolate(a.root,'dcat-'+a.root.name)
    else:run(a.root,a.kind,a.profile,a.source)
