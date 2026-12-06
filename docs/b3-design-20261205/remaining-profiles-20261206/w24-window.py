import datetime,fcntl,hashlib,json,os,pathlib,re,shutil,socket,subprocess,sys,time,traceback,urllib.request
root=pathlib.Path(sys.argv[1]).resolve()
assert root.name=='w24' and root.parent.name=='windows'
base=root.parent.parent
candidate=base/'candidates/full-c22';source=candidate/'source';container_name='dcat-b3-full-c22-w24-20261206';port=18952
state=dict(phase='PREPARING',started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),container=container_name,cards=[2,5],port=port,max_window_seconds=7200)
def save(phase):
 state.update(phase=phase,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());(root/'window-state.json').write_text(json.dumps(state,indent=2))
sys.path.insert(0,str(root/'profile-tools'))
def isolate():
 from card_isolation import isolate as checked_isolation
 checked_isolation(root,container_name)
def cleanup_before_stop():
 def post(action):
  req=urllib.request.Request('http://127.0.0.1:'+str(port)+'/b3/control',data=json.dumps(dict(action=action)).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=45) as response:return json.loads(response.read())
 result={}
 try:
  result['before']=post('audit')
  if any(r.get('value',{}).get('owner') is not None for r in result['before'].get('ranks',[])):result['clean']=post('clean')
  result['after']=post('audit')
  from campaign import audit_clean
  result['proven']=audit_clean(result['after'])
 except Exception as error:result.update(proven=False,error=repr(error))
 (root/'controller-cleanup.json').write_text(json.dumps(result,indent=2));state['final_cleanup_proven']=result['proven']
process=None
try:
 state['home_free_bytes']=shutil.disk_usage('/home').free;assert state['home_free_bytes']>=10*1024**3
 lock=open('/tmp/dcat-b3-cards-2-5.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',port))!=0
 assert json.loads((candidate/'cpu-container.json').read_bytes())['status']=='PASSED'
 assert json.loads((candidate/'no-device.json').read_bytes())['status']=='PASSED'
 manifest=json.loads((candidate/'source-manifest.json').read_bytes())
 for name,sha in manifest.items():assert hashlib.sha256((source/name).read_bytes()).hexdigest()==sha
 state['source_manifest_sha256']=hashlib.sha256((candidate/'source-manifest.json').read_bytes()).hexdigest()
 release=pathlib.Path('/home/dcat-q38-full-20261201/b2-screenshot-r2-20261205/release')
 for name,sha in json.loads((candidate/'dependencies.json').read_bytes()).items():assert hashlib.sha256((release/'wheels'/name).read_bytes()).hexdigest()==sha
 script='''set -euo pipefail
unset PYTHONPATH
source /usr/local/Ascend/cann/set_env.sh
unset ASCEND_RT_VISIBLE_DEVICES
python -m pip install --no-index --no-deps --no-compile /baseline/wheels/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
export PYTHONDONTWRITEBYTECODE=1
export DCAT_B3_HCCL_LIBRARY=/candidate/native/libb3_hccl_quant.so
export DCAT_B3_HCCL_SHA256=379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17
export LD_PRELOAD=/candidate/native/libb3_hccl_quant.so
export DCAT_B3_KV_ENGINE=1
export DCAT_B3_PORT=18952 DCAT_B3_AUTHORITY=dedicated-candidate DCAT_B3_MODE=daily
export DCAT_B3_NATIVE_LIBRARY=/baseline/native/libdcat_postwrite.so
export DCAT_B3_NATIVE_SHA256=d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 OMP_NUM_THREADS=4 TASK_QUEUE_ENABLE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -c 'import acl; import vllm_ascend.worker.worker; print("B3_WORKER_IMPORT_OK")'
dcatpfi-b3-registry export-cfe --output /evidence/b3.cfe
exec python -m dcatpfi_tools.b3_serve --model /model --served-model-name acceptance --host 127.0.0.1 --port 18952 --dtype bfloat16 --quantization ascend --tensor-parallel-size 2 --distributed-executor-backend mp --enforce-eager --no-enable-prefix-caching --no-async-scheduling --enable-chunked-prefill --max-num-batched-tokens 8192 --max-model-len 8192 --max-num-seqs 8 --mm-processor-cache-gb 0 --block-size 128 --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.b3_extension.B3Extension --limit-mm-per-prompt '{"image":1,"video":0}'
'''
 (root/'launch.sh').write_text(script)
 args=['docker','run','--runtime','runc','--name',container_name,'--label','dcat.task=b3-pilot','-e','DCAT_B3_URL=http://127.0.0.1:18952','--network','host','--cpus','12','--memory','64g','--shm-size','4g']
 for dev in ['davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc']:args+=['--device','/dev/'+dev]
 mounts=[(candidate,'/candidate','ro'),(root,'/evidence','rw'),(release,'/baseline','ro'),('/home/models/Eco-Tech/Qwen3.8-27B-w8a8','/model','ro'),('/usr/local/Ascend/driver','/usr/local/Ascend/driver','ro'),('/usr/local/dcmi','/usr/local/dcmi','ro'),('/dev/null','/etc/ld.so.preload','ro')]
 for lib,digest in [('libascendcl.so','123d67c313f743e5d6f2e856f40c24d5edac376975cf0a7a1019e079b4171480'),('libruntime.so','7bc2b610dff552df2f114c95701156b4aba43ffcba24e06e3c249e1cf57bbc21')]:
  path=pathlib.Path('/home/dcat-q38-full-20261201/manual-mapped-runtime')/lib;assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
  mounts.append((path,'/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/'+lib,'ro'))
 for src,dst,mode in mounts:args+=['-v',str(src)+':'+dst+':'+mode]
 args+=['--entrypoint','bash','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','/evidence/launch.sh']
 (root/'launch.json').write_text(json.dumps(args,indent=2));state['cards_taken_epoch']=time.time();state['stop_new_work_epoch']=time.time()+6900;state['hard_end_epoch']=time.time()+7200;save('ISOLATION_STARTING');isolate()
 process=subprocess.Popen(args,stdout=(root/'vllm.log').open('w'),stderr=subprocess.STDOUT);save('VLLM_STARTING')
 end=time.monotonic()+max(0,state['hard_end_epoch']-time.time());ready=False
 while time.monotonic()<end and not (root/'STOP').exists():
  if process.poll() is not None:raise RuntimeError('VLLM_EXITED:'+str(process.returncode))
  isolate()
  if time.time()>=state['stop_new_work_epoch']:(root/'STOP_AFTER_ITEM').touch()
  if not ready:
   try:
    with urllib.request.urlopen('http://127.0.0.1:18952/health',timeout=2):pass
    req=urllib.request.Request('http://127.0.0.1:18952/b3/control',data=json.dumps(dict(action='bootstrap')).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as reply:raw=reply.read()
    (root/'bootstrap.json').write_bytes(raw);boot=json.loads(raw);assert boot['exit_code']==0
    state['configure_seconds']=boot['configure_seconds'];ready=True
    save('READY')
   except Exception as error:
    state['last_startup_error']=str(error);save('VLLM_STARTING')
  state['heartbeat_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(state['phase'])
  time.sleep(5)
 state['stop_reason']='OWNER_STOP' if (root/'STOP').exists() else 'BOUNDED_WINDOW_END'
except BaseException:
 state['error']=traceback.format_exc();save('FAILED')
finally:
 if process is not None and process.poll() is None:
  (root/'STOP_AFTER_ITEM').touch()
  cleanup_before_stop()
  subprocess.run(['docker','stop','--time','60',container_name],timeout=80)
 state.update(isolation_removed=True,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save('WINDOW_CLOSED')
