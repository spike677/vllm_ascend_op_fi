"""Bounded c22 acceptance window. Fixed tools, no retry or repair."""
import datetime,fcntl,hashlib,json,os,shutil,socket,subprocess,sys,time,traceback,urllib.request
from pathlib import Path


def run(root,policy=None):
    root=Path(root).resolve();config=json.loads((root/'window-config.json').read_bytes())
    base=root.parent.parent;port=config['port'];name=config['container']
    program=config.get('executor','rc1_acceptance_executor.py')
    mode=config.get('mode','acceptance')
    if policy is None:
        assert ((mode=='acceptance' and program in ('rc1_acceptance_executor.py','rc1_profile_executor.py')) or
                (mode=='daily' and program in ('server_executor.py','rc1_daily_executor.py') and not config.get('negative_controls')))
        assert root.parent.name=='rc1-acceptance-20261206' and name.startswith('dcat-rc1-acceptance-')
    else:policy.validate_root(root,config)
    sys.path.insert(0,str(root/'tools-r3'))
    from rc1_candidate import select
    candidate=select(base,config) if policy is None else policy.select(base,config)
    from card_isolation import isolate
    from rc1_acceptance_review import audit_zero
    def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    state=dict(phase='PREPARING',pid=os.getpid(),container=name,port=port,cards=[2,5],max_window_seconds=7200)
    def save(phase):
        state.update(phase=phase,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        temporary=root/'window-state.tmp';temporary.write_text(json.dumps(state,indent=2));temporary.replace(root/'window-state.json')
    def post(action):
        request=urllib.request.Request(f'http://127.0.0.1:{port}/b3/control',data=json.dumps(dict(action=action)).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=60) as response:return json.load(response)
    process=executor=None
    try:
        state['home_free_bytes']=shutil.disk_usage('/home').free
        assert state['home_free_bytes']>=10*1024**3
        if policy is not None:policy.validate_prerequisite(root,config)
        lock=open('/tmp/dcat-b3-cards-2-5.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',port))!=0
        if policy is None:
            for file in ('cpu-container.json','no-device.json'):assert json.loads((candidate/file).read_bytes())['status']=='PASSED'
        else:policy.validate_candidate(candidate)
        state['source_manifest_sha256']=digest(candidate/'source-manifest.json')
        assert state['source_manifest_sha256']==config['source_manifest_sha256']
        for file,sha in json.loads((candidate/'source-manifest.json').read_bytes()).items():
            assert digest(candidate/'source'/file)==sha
        for file,sha in config['tool_manifest'].items():assert digest(root/'tools-r3'/file)==sha
        for file,sha in config['input_manifest'].items():assert digest(root/file)==sha
        plan=json.loads((root/'plan.json').read_bytes())
        assert plan['source_manifest_sha256']==state['source_manifest_sha256'] and plan.get('mode','daily')==mode
        args=json.loads((root/'launch.json').read_bytes())
        assert args[args.index('--name')+1]==name
        from launch_contract import validate
        transport=validate(args,(root/'launch.sh').read_text(),port,name,mode=mode)
        if policy is not None:policy.validate_launch(config,args,(root/'launch.sh').read_text())
        (root/'transport-preflight.json').write_text(json.dumps(transport,indent=2))
        state.update(cards_taken_epoch=time.time(),stop_new_work_epoch=time.time()+6600,hard_end_epoch=time.time()+7200)
        save('ISOLATION_STARTING');isolate(root,name)
        process=subprocess.Popen(args,stdout=(root/'vllm.log').open('w'),stderr=subprocess.STDOUT)
        save('VLLM_STARTING');ready=False;started=time.monotonic();paused=False;attempt=0;blocked=[]
        while time.time()<state['hard_end_epoch'] and not (root/'STOP').exists():
            if process.poll() is not None:raise RuntimeError('VLLM_EXITED:'+str(process.returncode))
            isolate(root,name)
            if time.time()>=state['stop_new_work_epoch']:(root/'STOP_AFTER_ITEM').touch()
            if not ready:
                if time.monotonic()-started>1200:raise RuntimeError('STARTUP_TIMEOUT')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2):pass
                    boot=post('bootstrap')
                    assert boot['exit_code']==0 and boot['mode']==mode
                    installed=json.loads((root/'installed-identity.json').read_bytes())
                    assert installed['source_manifest_sha256']==state['source_manifest_sha256']
                    (root/'bootstrap.json').write_text(json.dumps(boot,indent=2))
                    if policy is not None:
                        proof=policy.validate_bootstrap(root,config,boot)
                        (root/'survey-bootstrap-comparison.json').write_text(json.dumps(proof,indent=2))
                    state['configure_seconds']=boot['configure_seconds'];ready=True;save('READY')
                    if config.get('capture_environment'):
                        from rc1_environment_identity import collect
                        try:
                            (root/'actual-environment.json').write_text(json.dumps(collect(root),indent=2)+'\n')
                        except Exception as error:
                            raise RuntimeError('ENVIRONMENT_CAPTURE_FAILED:'+repr(error)) from error
                    if config.get('negative_controls'):
                        from rc1_negatives import run as run_negatives
                        run_negatives(root)
                    executor=subprocess.Popen([sys.executable,'-S',str(root/'tools-r3'/program),str(root),str(root/'plan.json')],
                                              stdout=(root/'executor.log').open('w'),stderr=subprocess.STDOUT)
                except (urllib.error.URLError,TimeoutError,ConnectionError) as error:
                    state['last_startup_error']=repr(error)
            if executor is not None and executor.poll() is not None:
                state['executor_returncode']=executor.returncode
                if executor.returncode==0 or not config.get('reviewable_pause'):break
                if time.time()>=state['stop_new_work_epoch']:break
                if not paused:
                    failed=root/f'executor-{attempt}-failed.json'
                    failed.write_bytes((root/'executor-state.json').read_bytes())
                    state['failure_sha256']=digest(failed);state['failed_item']=json.loads(failed.read_bytes()).get('item')
                    audit=post('audit');(root/f'pause-{attempt}-audit.json').write_text(json.dumps(audit,indent=2))
                    if not audit_zero(audit,[0,1]):raise RuntimeError('PAUSE_REQUIRES_PROVEN_CLEAN_STATE')
                    paused=True;state['review_decision_path']=str(root/f'continue-{attempt}.json');save('AWAITING_REVIEW')
                decision_path=root/f'continue-{attempt}.json'
                if decision_path.exists():
                    from rc1_continuation import resume_plan
                    original=json.loads((root/'plan.json').read_bytes());decision=json.loads(decision_path.read_bytes())
                    checkpoint=json.loads((root/original['output']/'queue-state.json').read_bytes())
                    failed=json.loads((root/f'executor-{attempt}-failed.json').read_bytes())
                    # Every input and executable stays bound to the initial manifest.
                    for file,sha in config['input_manifest'].items():assert digest(root/file)==sha
                    for file,sha in config['tool_manifest'].items():assert digest(root/'tools-r3'/file)==sha
                    plan=resume_plan(original,checkpoint,failed,decision,state['failure_sha256'],post('audit'))
                    blocked=sorted(set(blocked)|set(decision['blocked_names']));state['reviewed_blocked_names']=blocked
                    if not plan['items']:break
                    attempt+=1;plan_path=root/f'resume-plan-{attempt}.json';plan_path.write_text(json.dumps(plan,indent=2))
                    paused=False;save('READY')
                    executor=subprocess.Popen([sys.executable,'-S',str(root/'tools-r3'/program),str(root),str(plan_path)],
                                              stdout=(root/f'executor-{attempt}.log').open('w'),stderr=subprocess.STDOUT)
            state['heartbeat_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save('AWAITING_REVIEW' if paused else ('READY' if ready else 'VLLM_STARTING'))
            time.sleep(5)
    except BaseException:
        state['error']=traceback.format_exc();save('FAILED')
    finally:
        (root/'STOP_AFTER_ITEM').touch()
        if process is not None and process.poll() is None:
            cleanup={}
            try:
                cleanup['before']=post('audit')
                if any(r.get('value',{}).get('owner') is not None for r in cleanup['before'].get('ranks',[])):cleanup['clean']=post('clean')
                cleanup['after']=post('audit');cleanup['proven']=audit_zero(cleanup['after'],[0,1])
            except Exception as error:cleanup.update(proven=False,error=repr(error))
            (root/'controller-cleanup.json').write_text(json.dumps(cleanup,indent=2));state['final_cleanup_proven']=cleanup['proven']
            subprocess.run(['docker','stop','--time','30',name],capture_output=True,timeout=45)
        if executor is not None and executor.poll() is None:
            try:executor.wait(timeout=40)
            except subprocess.TimeoutExpired:executor.terminate();executor.wait(timeout=10)
        state.update(isolation_removed=True,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save('WINDOW_CLOSED')
        files={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.json','controller.log')}
        (root/'SHA256SUMS.json').write_text(json.dumps(files,indent=2))


if __name__=='__main__':run(sys.argv[1])
