"""Remote host controller for one bounded B.1 window on cards 2/5."""
import datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path

def runtime_environment(paths):
    return 'source /usr/local/Ascend/cann/set_env.sh\nunset ASCEND_RT_VISIBLE_DEVICES\nexport PYTHONPATH='+':'.join(paths)+':${PYTHONPATH:-}\n'

def main(root, *, host_driver=None, scenarios=('normal','unverified')):
    root=Path(root).resolve();source=root/'source';ev=root/'evidence';ev.mkdir()
    socketroot=Path('/run/dcatpfi-b1')/root.name;socketroot.mkdir(parents=True,mode=0o700)
    fixed=Path('/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat')
    if fixed.resolve()!=fixed:raise ValueError('B1_HOST_ENTRY_PATH_REDIRECTED')
    if fixed.exists() and not (fixed/'.blue-simulator.json').is_file():raise ValueError('B1_EXISTING_FOREIGN_ENTRY_PRESERVED')
    fixed.mkdir(parents=True,exist_ok=True)
    previous=json.loads((fixed/'.blue-simulator.json').read_bytes()) if (fixed/'.blue-simulator.json').exists() else None
    for name in ('dcat','dcatpfi-registry'):
        target=fixed/name
        if target.exists() and (previous is None or hashlib.sha256(target.read_bytes()).hexdigest()!=previous['files'].get(name)):raise ValueError('B1_EXISTING_ENTRY_CHANGED:'+name)
        target.write_bytes((source/'tools/legacy-cfe-bin'/name).read_bytes());target.chmod(0o755)
    (fixed/'.blue-simulator.json').write_text(json.dumps(dict(owner='BLUE_P5_B1_SIMULATED_ENTRY',files={n:hashlib.sha256((fixed/n).read_bytes()).hexdigest() for n in ('dcat','dcatpfi-registry')})))
    venv=Path('/opt/dcatpfi/venv312')
    if not venv.exists():subprocess.run([sys.executable,'-m','venv',str(venv)],check=True)
    wheels=sorted((source/'installed-candidate/wheels').glob('*.whl'))+sorted((source/'optional-wheel').glob('*.whl'))
    if len(wheels)!=4:raise ValueError('B1_FOUR_WHEELS_REQUIRED')
    subprocess.run([str(venv/'bin/python'),'-m','pip','install','--no-index','--no-deps','--no-compile','--force-reinstall',*[str(p) for p in wheels]],check=True)
    subprocess.run([str(venv/'bin/python'),'-c',"import dcatpfi_tools.legacy_entry,dcatpfi_effect; print('HOST_FRONTEND_IMPORT_OK')"],check=True)
    paths=['/opt/dcat-rf','/source/reference_host','/source','/source/experiments/q38_a2_full_20261201','/source/experiments/worker_core_v11_20261118','/source/experiments/blue_rows14_40_38_20261201','/source/experiments/blue_rows28_6_8_20261201']
    command='set -eu\n'+runtime_environment(paths)+'python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-rf /source/installed-candidate/wheels/*.whl /source/optional-wheel/*.whl\nexport DCAT_INSTALLED_SITE=/opt/dcat-rf\npython /source/tools/check_q38_candidate_install.py --site /opt/dcat-rf --candidate /source/installed-candidate --output /evidence/install.json\nexec python /source/experiments/q38_a2_full_20261201/b1_probe.py --socket-root '+str(socketroot)+'\n'
    if scenarios != ('normal','unverified'):
        if scenarios != ('normal',):raise ValueError('B1_DEMO_NORMAL_ONLY')
        command=command.rstrip()+' --scenarios normal\n'
    (root/'cmd.sh').write_text(command)
    args=['docker','run','--runtime','runc','--name','dcat-q38-'+root.name,'--label','dcat.task=q38-full','--network','none','--cpus','12','--memory','64g','--shm-size','4g']
    for dev in ('davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc'):args+=['--device','/dev/'+dev]
    for src,dst,mode in [(str(source),'/source','ro'),('/home/models/Eco-Tech/Qwen3.8-27B-w8a8','/model','ro'),(str(ev),'/evidence','rw'),(str(root/'cmd.sh'),'/cmd.sh','ro'),(str(socketroot),str(socketroot),'rw'),('/usr/local/Ascend/driver','/usr/local/Ascend/driver','ro'),('/usr/local/dcmi','/usr/local/dcmi','ro'),('/dev/null','/etc/ld.so.preload','ro'),('/usr/local/sbin/npu-smi','/usr/local/bin/npu-smi','ro')]:args+=['-v',src+':'+dst+':'+mode]
    env=dict(PYTHONPATH=':'.join(paths),PYTHONDONTWRITEBYTECODE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_ALLOW_INSECURE_SERIALIZATION='1',VLLM_HOST_IP='127.0.0.1',GLOO_SOCKET_IFNAME='lo',HCCL_CONNECT_TIMEOUT='120',HCCL_EXEC_TIMEOUT='120',OMP_NUM_THREADS='4',TASK_QUEUE_ENABLE='0',VLLM_SERVER_DEV_MODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    for k,v in env.items():args+=['-e',k+'='+v]
    args+=['--entrypoint','bash','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','/cmd.sh']
    (root/'launch.json').write_text(json.dumps(dict(command=args,host_frontend=str(fixed/'dcat'),venv=str(venv),socket_root=str(socketroot)),indent=2))
    monitor=process=None;result=dict(status='STARTED')
    try:
        monitor=subprocess.Popen([sys.executable,'-S',str(source/'b1/exclusive_window.py'),str(root),'7200'],stdout=(root/'monitor.log').open('w'),stderr=subprocess.STDOUT)
        time.sleep(10)
        if monitor.poll() is not None:raise RuntimeError('B1_ISOLATION_EXITED')
        process=subprocess.Popen(args,stdout=(root/'process.log').open('w'),stderr=subprocess.STDOUT)
        from b1_host_driver import run
        result['host']=(host_driver or run)(ev,socketroot,source,process)
        result['exit_code']=process.wait(timeout=120)
        if result['exit_code']:raise RuntimeError('B1_CONTAINER_FAILED')
        result['status']='WINDOW_COMPLETE_REQUIRES_INDEPENDENT_REVIEW'
    except BaseException as error:result.update(status='FAILED',error=repr(error));raise
    finally:
        if process is not None and process.poll() is None:
            subprocess.run(['docker','stop','--time','45','dcat-q38-'+root.name],timeout=60)
            process.wait(timeout=30)
        (root/'release').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat())
        if monitor is not None:
            try:monitor.wait(timeout=45)
            except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=10)
        result.update(isolation_removed=monitor is None or monitor.poll() is not None,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (root/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main(sys.argv[1])
