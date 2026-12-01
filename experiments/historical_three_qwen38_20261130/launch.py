"""Copy frozen experimental sources; run a bounded, task-owned TP2 container."""
import base64,hashlib,json,pathlib,subprocess,sys
HERE=pathlib.Path(__file__).resolve().parent
OLD=HERE/'native_20261027'
files={p.name:p.read_bytes() for p in [HERE/'probe.py',HERE/'review.py',HERE/'alias_census.py',HERE/'view_write_probe.py',HERE/'continuous_batch.py',HERE/'mixed_batch.py',HERE/'gates.py',OLD/'native_backend.cpp',OLD/'backend_control.py']}
for p in (HERE/'action_support').glob('*.py'):files['action_support/'+p.name]=p.read_bytes()
alias_target=None
if '--alias-fault' in sys.argv:
    census=json.loads((HERE/'alias_census_qwen38_20261201.json').read_text(encoding='utf-8'))
    assert census['status']=='QUALIFIED','CENSUS_NOT_QUALIFIED'
    alias_target=census['selected_site']
capture_from=next((a.split('=',1)[1] for a in sys.argv if a.startswith('--capture-from=')),None)
capture_reference=next((a.split('=',1)[1] for a in sys.argv if a.startswith('--capture-reference=')),None)
assert not (capture_from and capture_reference)
if capture_from or capture_reference:
    reference_path=(HERE/capture_reference).resolve() if capture_reference else HERE/'evidence'/capture_from/'evidence/report.json'
    assert reference_path.is_relative_to(HERE.resolve())
    qualification=reference_path.read_bytes()
    q=json.loads(qualification)
    from gates import capture_reference_valid
    assert capture_reference_valid(q),'QUALIFICATION_FAILED'
    files['qualified.json']=qualification
payload={n:base64.b64encode(b).decode() for n,b in files.items()}
program=r'''
import pathlib,subprocess,json,base64,hashlib,datetime,shlex,re
root=pathlib.Path('/home/dcat-historical-three-20261130')/ATTEMPT
root.mkdir(parents=True,exist_ok=False);source=root/'source';source.mkdir();ev=root/'evidence';ev.mkdir()
for name,b in PAYLOAD.items():
    (source/name).parent.mkdir(parents=True,exist_ok=True)
    (source/name).write_bytes(base64.b64decode(b))
manifest={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in PAYLOAD}
(root/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
import time
def scan_holders():
    ids=subprocess.check_output(['docker','ps','-q'],text=True).split()
    containers=json.loads(subprocess.check_output(['docker','inspect',*ids],text=True)) if ids else []
    holders=[]
    for c in containers:
        devices=c.get('HostConfig',{}).get('Devices') or []
        overlap=[d['PathOnHost'] for d in devices if d.get('PathOnHost') in ('/dev/davinci2','/dev/davinci5','/dev')]
        cards={int(m.group(1)) for d in devices if (m:=re.fullmatch('/dev/davinci([0-9]+)',d.get('PathOnHost','')))}
        if overlap:holders.append({'name':c['Name'],'image':c['Config']['Image'],'devices':overlap,'exclusive_to_2_5':bool(cards) and cards<={2,5}})
    return holders
history=[]
for attempt in range(31):
    holders=scan_holders()
    history.append({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'holders':holders})
    if not any(h['exclusive_to_2_5'] for h in holders):break
    if attempt<30:time.sleep(1)
(root/'device-preflight.json').write_text(json.dumps({'checks':history,'holders':holders},indent=2))
if any(h['exclusive_to_2_5'] for h in holders):
    (root/'exit.json').write_text(json.dumps({'not_launched':True,'reason':'DEVICE_NAMESPACE_HELD','holders':holders}))
    raise RuntimeError('DEVICE_NAMESPACE_HELD: only task-owned containers may be stopped; '+str(holders))
image='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
build="""source /usr/local/Ascend/cann/set_env.sh
mkdir -p /study/runtime/vendor/op_api/lib
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fPIC -shared /study/native_backend.cpp -I/usr/local/Ascend/cann/include -L/usr/local/Ascend/cann/lib64 -lascendcl -lnnopbase -ldl -pthread -Wl,-z,defs -Wl,-soname,libcust_opapi.so -o /study/runtime/vendor/op_api/lib/libcust_opapi.so
"""
r=subprocess.run(['docker','run','--rm','--runtime','runc','--network','none','-v',str(source)+':/study:rw','--entrypoint','bash',image,'-ec',build],capture_output=True,text=True,timeout=180)
(root/'build.log').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stdout+r.stderr
(root/'build.json').write_text(json.dumps({'source_sha256':manifest['native_backend.cpp'],'library_sha256':hashlib.sha256((source/'runtime/vendor/op_api/lib/libcust_opapi.so').read_bytes()).hexdigest(),'image':image,'command':build},indent=2))
name='dcat-historical-three-'+ATTEMPT
args=['docker','run','--rm','--runtime','runc','--name',name,'--label','dcat.task=historical-three','--network','none','--cpus','12','--memory','64g','--shm-size','4g']
for d in ['davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc']:args+=['--device','/dev/'+d]
for src,dest,mode in [('/usr/local/Ascend/driver','/usr/local/Ascend/driver','ro'),('/usr/local/dcmi','/usr/local/dcmi','ro'),('/dev/null','/etc/ld.so.preload','ro'),(str(source),'/study','ro'),(str(ev),'/evidence','rw'),('/home/models/Eco-Tech/Qwen3.8-27B-w8a8','/model','ro')]:args+=['-v',src+':'+dest+':'+mode]
env=dict(PYTHONPATH='/study',PYTHONDONTWRITEBYTECODE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_ALLOW_INSECURE_SERIALIZATION='1',VLLM_HOST_IP='127.0.0.1',GLOO_SOCKET_IFNAME='lo',HCCL_CONNECT_TIMEOUT='120',HCCL_EXEC_TIMEOUT='120',OMP_NUM_THREADS='4',TASK_QUEUE_ENABLE='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',DCAT_DQ_V2_ENABLE='1',DCAT_REAL_OPAPI='/usr/local/Ascend/cann/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/aarch64/libopapi.so',ASCEND_CUSTOM_OPP_PATH='/study/runtime/vendor:/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer')
if 'qualified.json' in PAYLOAD:env['HIST_CAPTURE_FROM']='/study/qualified.json'
if CAPTURE_ENABLED:
    env['PYTHONPATH']='/study:/msprobe_packages'
    env['HIST_MSPROBE']='1'
    args+=['-v','/home/batch-scale-dynamic-msprobe-20261023/python_packages/msprobe:/msprobe_packages/msprobe:ro',
           '-v','/home/dcat-historical-three-20261130/msprobe-deps:/observerdeps:ro']
if DIAGNOSTIC_ENABLED:env['HIST_DIAGNOSTIC']='1'
if INPROCESS_ENABLED:env['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
if ALIAS_CENSUS_ENABLED:env['HIST_ALIAS_CENSUS']='1'
if LEVEL_OPTION:env['HIST_LEVEL']=LEVEL_OPTION
if MIXED_ENABLED:env['HIST_MIXED']='1'
if __ALIAS_TARGET_VALUE__:env['HIST_ALIAS_TARGET']=__ALIAS_TARGET_VALUE__
for k,v in env.items():args+=['-e',k+'='+v]
args+=['-e','HIST_CORPUS='+STUDY_CORPUS]
args+=['--entrypoint','bash',image,'-ec','source /usr/local/Ascend/cann/set_env.sh\nunset ASCEND_RT_VISIBLE_DEVICES\nexec python -u /study/probe.py']
(root/'launch.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cards':[2,5],'command':args,'msprobe_requested':CAPTURE_ENABLED},indent=2))
controller="""import subprocess,pathlib,json,datetime
p=pathlib.Path(ROOT)
try:
 r=subprocess.run(ARGS,stdout=(p/'process.log').open('w'),stderr=subprocess.STDOUT,timeout=1500)
 result={'exit_code':r.returncode}
except subprocess.TimeoutExpired:
 subprocess.run(['docker','stop','--time','20',NAME],capture_output=True)
 result={'timeout':True}
result['ended_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(p/'exit.json').write_text(json.dumps(result))
""".replace('ROOT',repr(str(root))).replace('NAME',repr(name)).replace('ARGS',repr(args))
compile(controller,'controller.py','exec')
(root/'controller.py').write_text(controller)
p=subprocess.Popen(['/root/miniconda3/bin/python','-S',str(root/'controller.py')],stdout=(root/'controller.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'pid':p.pid,'root':str(root),'manifest':manifest}))
'''.replace('ATTEMPT',repr(sys.argv[1])).replace('STUDY_CORPUS',repr(sys.argv[2] if len(sys.argv)>2 else 'short')).replace('CAPTURE_ENABLED',repr('--capture' in sys.argv)).replace('DIAGNOSTIC_ENABLED',repr('--diagnostic' in sys.argv)).replace('INPROCESS_ENABLED',repr('--inprocess' in sys.argv)).replace('ALIAS_CENSUS_ENABLED',repr('--alias-census' in sys.argv)).replace('MIXED_ENABLED',repr('--mixed' in sys.argv)).replace('LEVEL_OPTION',repr(next((a[8:] for a in sys.argv if a.startswith('--level=')),None))).replace('__ALIAS_TARGET_VALUE__',repr(alias_target)).replace('PAYLOAD',repr(payload))
compile(program,'remote_launch.py','exec')
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=program,text=True,capture_output=True)
print(r.stdout);print(r.stderr);r.check_returncode()
