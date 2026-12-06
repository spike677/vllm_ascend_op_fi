"""Bounded, dedicated readonly survey window; no injection endpoint or repair."""
import datetime,hashlib,json,os,pathlib,shutil,socket,subprocess,sys,time,traceback,urllib.error,urllib.request

SOURCE='28300c007d4e39fbae5dea76f8e2c4335b2ba60695f9fff1baca37d94152f3b4'
IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
MODELS={'qwen':'/home/models/Eco-Tech/Qwen3.8-27B-w8a8',
        'v2':'/home/haoran/models/DeepSeek-V2-Lite-W8A8'}
EXTENSION='demoncat.runtime.vllm_ascend.worker_extension.v11_survey_extension.V11SurveyExtension'


def require(value,reason):
    if not value:raise ValueError('V11_SURVEY_WINDOW_'+reason)


def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(pathlib.Path(path).read_bytes())


def validate(config,args,script):
    require(config['profile'] in MODELS and config['source_manifest_sha256']==SOURCE,'CANDIDATE')
    require(config['container'].startswith('dcat-v11-survey-') and args[args.index('--name')+1]==config['container'],'CONTAINER')
    require(IMAGE in args and config['port'] in (18963,18964),'IMAGE_OR_PORT')
    require('--host 127.0.0.1' in script and '--port '+str(config['port']) in script,'LOOPBACK_ENDPOINT')
    require('v11_survey_server.py' in script and EXTENSION in script,'READONLY_EXTENSION')
    require('b3_serve' not in script and 'b3_server' not in script,'INJECTION_SERVER')
    preload=[line for line in script.splitlines() if 'LD_PRELOAD' in line]
    require(preload==['export LD_PRELOAD=/candidate/native/libb3_hccl_quant.so'],'UNCHANGED_NATIVE_PRELOAD')
    require('export DCAT_B3_HCCL_LIBRARY=/candidate/native/libb3_hccl_quant.so' in script and
            'export DCAT_B3_HCCL_SHA256=379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17' in script,'NATIVE_IDENTITY')
    require('--tensor-parallel-size 2' in script and '--enable-expert-parallel' not in script,'TP2_EP_OFF')
    mounts=[args[i+1] for i,v in enumerate(args[:-1]) if v in ('-v','--volume')]
    require(MODELS[config['profile']]+':/model:ro' in mounts,'READONLY_MODEL')
    require(len([v for v in mounts if ':/model:' in v])==1,'DUPLICATE_MODEL')
    require(any(v.endswith(':/candidate:ro') for v in mounts),'READONLY_CANDIDATE')
    devices=[v.split('=',1)[1] for v in args if v.startswith('--device=')]+[args[i+1] for i,v in enumerate(args[:-1]) if v=='--device']
    cards=[v.split(':')[0] for v in devices if pathlib.Path(v.split(':')[0]).name.removeprefix('davinci').isdigit()]
    require(sorted(cards)==['/dev/davinci2','/dev/davinci5'],'CARDS')
    return dict(status='PASSED',profile=config['profile'],source_manifest_sha256=SOURCE,model_readonly=True,injection_server=False,native_preload='ORIGINAL_LIBRARY_UNARMED')


def run(root):
    import fcntl
    root=pathlib.Path(root).resolve();require(root.parent.name=='v11-a2-20261206','ROOT')
    config=load(root/'window-config.json');base=root.parent.parent;candidate=base/'v11-candidates/a04'
    sys.path.insert(0,str(root/'tools'))
    from card_isolation import isolate
    from survey_result_review import review
    state=dict(phase='PREPARING',pid=os.getpid(),cards=[2,5],injection_allowed=False,qualification_granted=False)
    def save(phase):
        state.update(phase=phase,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        tmp=root/'window-state.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(root/'window-state.json')
    process=None;proved=False
    try:
        require(shutil.disk_usage('/home').free>=10*1024**3,'DISK')
        lock=open('/tmp/dcat-b3-cards-2-5.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with socket.socket() as sock:require(sock.connect_ex(('127.0.0.1',config['port']))!=0,'PORT_IN_USE')
        require(sha(candidate/'source-manifest.json')==SOURCE,'SOURCE_MANIFEST')
        manifest=load(candidate/'source-manifest.json')
        for path,h in manifest.items():require(sha(candidate/'source'/path)==h,'SOURCE_BYTES:'+path)
        cpu=load(candidate/'cpu.json');require(cpu['status']=='PASSED' and cpu['tests']==235 and not cpu['failures'] and not cpu['errors'],'CPU')
        require(cpu['files'] and all(manifest.get(p)==h for p,h in cpu['files'].items()),'CPU_SOURCE_BYTES')
        record=load(candidate/'no-device.json');require(record['status']=='PASSED' and record['tests']==235 and record['source_manifest_sha256']==SOURCE and record['no_devices'] is True and not record['source_imports'],'NO_DEVICE_INSTALL')
        for path,h in config['tool_manifest'].items():require(sha(root/'tools'/path)==h,'TOOL_CHANGED:'+path)
        for path,h in config['input_manifest'].items():require(sha(root/path)==h,'INPUT_CHANGED:'+path)
        args=load(root/'launch.json');preflight=validate(config,args,(root/'launch.sh').read_text())
        (root/'preflight.json').write_text(json.dumps(preflight,indent=2))
        state.update(container=config['container'],source_manifest_sha256=SOURCE,started_epoch=time.time(),hard_end_epoch=time.time()+7200)
        isolate(root,config['container']);save('VLLM_STARTING')
        process=subprocess.Popen(args,stdout=(root/'vllm.log').open('x'),stderr=subprocess.STDOUT)
        ready=False
        while time.time()<state['hard_end_epoch'] and not (root/'STOP').exists():
            require(process.poll() is None,'SERVICE_EXITED')
            isolate(root,config['container']);state['heartbeat_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save('VLLM_STARTING')
            require(time.time()-state['started_epoch']<1200,'STARTUP_TIMEOUT')
            try:
                with urllib.request.urlopen('http://127.0.0.1:'+str(config['port'])+'/health',timeout=2):ready=True
            except (urllib.error.URLError,TimeoutError,ConnectionError):time.sleep(5);continue
            if ready:break
        require(ready and not (root/'STOP').exists(),'STOPPED_BEFORE_SURVEY')
        installed=load(root/'installed-identity.json');require(installed['source_manifest_sha256']==SOURCE,'INSTALLED_IDENTITY')
        save('READONLY_SURVEY_RUNNING')
        with urllib.request.urlopen('http://127.0.0.1:'+str(config['port'])+'/v11/survey',timeout=120) as response:
            raw=response.read();(root/'survey.json').write_bytes(raw)
        proof=review(json.loads(raw),expected_recipes=config['internal_recipes'],require_c22_equivalent=config['profile']=='qwen')
        (root/'survey-review.json').write_text(json.dumps(proof,indent=2))
        proved=True
        if config['profile']=='qwen':require(all(r['supported']==67 and r['c22_equal'] for r in proof['ranks']),'QWEN_NOT_ALL_APPLICABLE')
        state.update(result='READONLY_REVIEWED',survey_sha256=sha(root/'survey.json'),review_sha256=sha(root/'survey-review.json'))
    except BaseException:
        state['error']=traceback.format_exc();save('FAILED')
    finally:
        if process is not None and process.poll() is None:
            try:
                stopped=subprocess.run(['docker','stop','--time','20',config['container']],capture_output=True,text=True,timeout=40)
                (root/'stop-result.json').write_text(json.dumps(dict(returncode=stopped.returncode,stdout=stopped.stdout,stderr=stopped.stderr),indent=2))
                state['container_stopped']=stopped.returncode==0
            except Exception as error:state.update(container_stopped=False,cleanup_error=repr(error))
        state.update(readonly_proven=proved,isolation_removed=True,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save('WINDOW_CLOSED')
        manifest={p.relative_to(root).as_posix():sha(p) for p in root.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.json','controller.log')}
        (root/'SHA256SUMS.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':run(sys.argv[1])
