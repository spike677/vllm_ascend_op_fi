"""Freeze a source snapshot and launch one <=25 minute physical 2/5 window."""
import argparse,base64,hashlib,io,json,pathlib,subprocess,tarfile
HERE=pathlib.Path(__file__).resolve().parent
REPO=HERE.parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',choices=['row28_census','row28_operator','row28_product','row6_product'],default='row28_census')
    p.add_argument('--attempt',required=True);p.add_argument('--research32',action='store_true');p.add_argument('--capture-from');p.add_argument('--fault33',action='store_true');p.add_argument('--mix',action='store_true');p.add_argument('--g22',action='store_true');p.add_argument('--pre-diagnostic',action='store_true');p.add_argument('--variant',default='row14_int8_token_post');p.add_argument('--minutes',type=int,default=25);a=p.parse_args()
    assert 10<=a.minutes<=60 and a.variant.replace('_','').isalnum()
    assert a.attempt.startswith('h') and a.attempt[1:].isdigit()
    files={}
    for folder in ['src','fault_injection','experiments/worker_core_v11_20261118']:
        for f in (REPO/folder).rglob('*'):
            if f.is_file() and f.suffix in ('.py','.json') and '__pycache__' not in f.parts:
                files[f.relative_to(REPO).as_posix()]=f.read_bytes()
    for f in (HERE.parent/'blue_rows14_40_38_20261201').iterdir():
        if f.is_file() and f.suffix in ('.py','.cpp'):files['demo/'+f.name]=f.read_bytes()
    files['demo/runtime_observer.cpp']=(REPO/'fault_injection/native_adapters/attention28/launch_observer.cpp').read_bytes()
    for f in HERE.iterdir():
        if f.is_file() and f.suffix in ('.py','.cpp'):files['demo/'+f.name]=f.read_bytes()
    monitor=(HERE.parent/'historical_three_qwen38_20261130/exclusive_window.py').read_bytes()
    # Equivalent null-safe label handling, local controller only.
    monitor=monitor.replace(b"c['Config'].get('Labels',{}).get", b"(c['Config'].get('Labels') or {}).get")
    files['demo/exclusive_window.py']=monitor
    if a.capture_from:
        ref=HERE/'evidence'/a.capture_from/'evidence/report.json'
        r=json.loads(ref.read_bytes())
        assert r['case']==a.case and r['recovery_exact'] and r['fault_answer_repeat_exact'],'CAPTURE_REFERENCE_NOT_QUALIFIED'
        reviewed=json.loads((ref.parents[1]/'review.json').read_bytes())
        assert reviewed['qualified_for_capture'] and reviewed['structural_passed'],'ANSWER_REVIEW_REQUIRED'
        assert reviewed['report_sha256']==hashlib.sha256(ref.read_bytes()).hexdigest(),'REFERENCE_REVIEW_SHA_MISMATCH'
        files['qualified.json']=ref.read_bytes()
        files['qualified-review.json']=(ref.parents[1]/'review.json').read_bytes()
    if a.g22:
        assert a.mix and a.case=='alias' and not a.capture_from
        old=HERE.parent/'historical_three_qwen38_20261130/evidence/g22'
        for f in (HERE/'g22_source').rglob('*'):
            if f.is_file() and f.suffix in ('.py','.cpp'):
                files['historical/'+f.relative_to(HERE/'g22_source').as_posix()]=f.read_bytes()
        files['g22-reference.json']=(old/'evidence/report.json').read_bytes()
        files['g22-selection.json']=(HERE/'g22-selection.json').read_bytes()
        files['g22-runtime-manifest.json']=(HERE/'g22-runtime-manifest.json').read_bytes()
    manifest={n:dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()) for n,raw in sorted(files.items())}
    manifest_raw=(json.dumps(manifest,indent=2)+'\n').encode()
    files['source_manifest.json']=manifest_raw
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w:gz') as tar:
        for name,raw in files.items():
            info=tarfile.TarInfo(name);info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
    local=HERE/'evidence'/a.attempt;local.mkdir(parents=True,exist_ok=False)
    (local/'source.tar.gz').write_bytes(archive.getvalue())
    (local/'source_manifest.json').write_bytes(manifest_raw)
    remote=r"""
import pathlib,json,base64,tarfile,io,subprocess,datetime
active=subprocess.check_output(['docker','ps','--filter','name=dcat-historical-','--format','{{.Names}}'],text=True).split()
assert not active,'PREVIOUS_TASK_CONTAINER_STILL_RUNNING:'+repr(active)
root=pathlib.Path('/home/dcat-blue-rows28-6-8-20261201')/ATTEMPT
root.parent.mkdir(exist_ok=True);root.mkdir(exist_ok=False);source=root/'source';source.mkdir();ev=root/'evidence';ev.mkdir()
cache=pathlib.Path('/home/dcat-historical-three-20261130/h-series-compiler-cache');cache.mkdir(exist_ok=True)
archive_bytes=base64.b64decode(PAYLOAD)
(root/'source.tar.gz').write_bytes(archive_bytes)
with tarfile.open(fileobj=io.BytesIO(archive_bytes),mode='r:gz') as tar:
    for member in tar.getmembers():
        assert member.isfile() and (source/member.name).resolve().is_relative_to(source.resolve())
    tar.extractall(source)
name='dcat-historical-rows2868-'+ATTEMPT
image='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
args=['docker','run','--rm','--runtime','runc','--name',name,'--label','dcat.task=historical-three','--network','none','--cpus','12','--memory','64g','--shm-size','4g']
for d in ['davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc']:args+=['--device','/dev/'+d]
for src,dest,mode in [('/usr/local/Ascend/driver','/usr/local/Ascend/driver','ro'),('/usr/local/dcmi','/usr/local/dcmi','ro'),('/dev/null','/etc/ld.so.preload','ro'),(str(source),'/source','ro'),(str(ev),'/evidence','rw'),('/home/models/Eco-Tech/Qwen3.8-27B-w8a8','/model','ro')]:args+=['-v',src+':'+dest+':'+mode]
args+=['-v',str(cache)+':/taskcache:rw']
env=dict(PYTHONPATH='/source/demo:/source/src:/source:/source/experiments/worker_core_v11_20261118',PYTHONDONTWRITEBYTECODE='1',VLLM_SERVER_DEV_MODE='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_ALLOW_INSECURE_SERIALIZATION='1',VLLM_HOST_IP='127.0.0.1',GLOO_SOCKET_IFNAME='lo',HCCL_CONNECT_TIMEOUT='120',HCCL_EXEC_TIMEOUT='120',OMP_NUM_THREADS='4',TASK_QUEUE_ENABLE='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
env['DEMO_MIX']='1' if MIX_CAPTURE else '0'
env['PYTHONPATH']+=':/source/historical'
if ALIAS_G22:
 (source/'historical/runtime').mkdir(exist_ok=True)
 import hashlib
 for item in json.loads((source/'g22-runtime-manifest.json').read_text()):
  f=pathlib.Path('/home/dcat-historical-three-20261130/g22/source/runtime')/item['path']
  assert f.stat().st_size==item['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256'],'G22_RUNTIME_DRIFT'
 env.update(HIST_CORPUS='long',HIST_ALIAS_TARGET='language_model.model.layers.31.self_attn.attn',HIST_MSPROBE='0',DCAT_DQ_V2_ENABLE='1',DCAT_REAL_OPAPI='/usr/local/Ascend/cann/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/aarch64/libopapi.so',ASCEND_CUSTOM_OPP_PATH='/source/historical/runtime/vendor:/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer')
 args+=['-v','/home/dcat-historical-three-20261130/g22/source/runtime:/source/historical/runtime:ro']
env['BLUE_HCCL_AUDIT_DIR']='/evidence'
env['BLUE_KV_VARIANT']=VARIANT_LITERAL
env['BLUE_PRE_ROPE_DIAGNOSTIC']=PRE_DIAGNOSTIC_LITERAL
env['DCAT_ROW38_EVIDENCE']='/evidence'
if CASE.startswith('missing_rank'):env['BLUE_HCCL_ENTRY_AUDIT']='1'
env.update(TRITON_CACHE_DIR='/taskcache/triton',TORCHINDUCTOR_CACHE_DIR='/taskcache/inductor')
if CAPTURE:
 env['PYTHONPATH']+=':/msprobe_packages'
 args+=['-v','/home/batch-scale-dynamic-msprobe-20261023/python_packages/msprobe:/msprobe_packages/msprobe:ro','-v','/home/dcat-historical-three-20261130/msprobe-deps:/observerdeps:ro']
for k,v in env.items():args+=['-e',k+'='+v]
program={'row6_product':'row6_product.py','row28_product':'row28_product.py','row28_operator':'row28_operator.py','row28_census':'row28_census.py','row38':'row38_product.py','missing_rank':'missing_rank.py','census':'census.py','row14':'kv_rows_product.py','row40':'kv_rows_product.py','row38_native':'row38_native_product.py','missing_rank_native':'missing_rank_native.py'}[CASE]
script='source /usr/local/Ascend/cann/set_env.sh\n'
env['BLUE_ROW28_CAPTURE']='1'
if CASE=='row6_product':
 script+='export BLUE_ROW6_EVIDENCE=/evidence\n'
elif CASE=='row28_product':
 script+='export BLUE_ROW28_EVIDENCE=/evidence\n'
elif CASE=='row28_operator':
 args+=['-v','/home/dcat-blue-rows28-6-8-20261201/h1/evidence:/previous:ro']
 script+='mkdir -p /evidence/runtime\npython /source/demo/build_observer.py\nexport LD_PRELOAD=/evidence/libobserver.so DCAT_ATTN_OBSERVER_DIR=/evidence/runtime\n'
elif CASE=='row28_census':
 script+='mkdir -p /evidence/capture\ntouch /evidence/capture/ARMED\ng++ -std=c++17 -shared -fPIC -O2 -I/usr/local/Ascend/cann/aarch64-linux/include /source/demo/launch_capture.cpp -ldl -o /evidence/liblaunch.so\nexport LD_PRELOAD=/evidence/liblaunch.so DCAT33_CAPTURE_DIR=/evidence/capture DCAT33_CAPTURE_ALL=1\n'
elif CASE.endswith('_native'):
 script+='python /source/demo/build_native.py --out /evidence\nexport BLUE_NATIVE_LIBRARY=/evidence/libblue_hccl_quant.so\nexport BLUE_NATIVE_SHA256=$(sha256sum /evidence/libblue_hccl_quant.so | cut -d \" \" -f 1)\nexport LD_PRELOAD=/evidence/libblue_hccl_quant.so\n'
else:
 script+='g++ -std=c++17 -shared -fPIC -O2 -I/usr/local/Ascend/cann/aarch64-linux/include /source/demo/hccl_observe.cpp -ldl -o /evidence/libhccl_observe.so\nsha256sum /evidence/libhccl_observe.so > /evidence/native-sha.txt\ng++ --version > /evidence/compiler.txt\nexport LD_PRELOAD=/evidence/libhccl_observe.so\n'
script+='unset ASCEND_RT_VISIBLE_DEVICES\nexec python -u /source/demo/'+program
args+=['--entrypoint','bash',image,'-ec',script]
(root/'launch.json').write_text(json.dumps(dict(command=args,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cards=[2,5],case=CASE,source_manifest_sha256=MSHA),indent=2))
controller='''import pathlib,subprocess,json,datetime,time
root=pathlib.Path(ROOT)
monitor=subprocess.Popen(['/root/miniconda3/bin/python','-S',str(root/'source/demo/exclusive_window.py'),str(root),str(WINDOW_SECONDS+60)],stdout=(root/'monitor.log').open('w'),stderr=subprocess.STDOUT)
result={}
try:
 time.sleep(15)
 if monitor.poll() is not None:raise RuntimeError('ISOLATION_MONITOR_EXITED')
 r=subprocess.run(ARGS,stdout=(root/'process.log').open('w'),stderr=subprocess.STDOUT,timeout=WINDOW_SECONDS)
 result['exit_code']=r.returncode
except BaseException as error:result['error']=repr(error)
finally:
 subprocess.run(['docker','stop','--time','15',NAME],capture_output=True,timeout=40)
 (root/'release').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat())
 try:monitor.wait(timeout=45)
 except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=10)
 result.update(ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),isolation_removed=monitor.poll() is not None)
 (root/'exit.json').write_text(json.dumps(result,indent=2))
'''.replace('ROOT',repr(str(root))).replace('NAME',repr(name)).replace('ARGS',repr(args))
compile(controller,'controller.py','exec');(root/'controller.py').write_text(controller)
process=subprocess.Popen(['/root/miniconda3/bin/python','-S',str(root/'controller.py')],stdout=(root/'controller.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(root=str(root),pid=process.pid,source_manifest_sha256=MSHA)))
""".replace('WINDOW_SECONDS',str(a.minutes*60)).replace('VARIANT_LITERAL',repr(a.variant)).replace('PRE_DIAGNOSTIC_LITERAL',repr('1' if a.pre_diagnostic else '0')).replace('ATTEMPT',repr(a.attempt)).replace('CASE',repr(a.case)).replace('RESEARCH',repr(' --research32' if a.research32 else '')).replace('MIX_CAPTURE',repr(a.mix)).replace('ALIAS_G22',repr(a.g22)).replace('CAPTURE',repr(bool(a.capture_from) or a.g22)).replace('FIA_REPLAY',repr(a.fault33)).replace('MSHA',repr(hashlib.sha256(manifest_raw).hexdigest())).replace('PAYLOAD',repr(base64.b64encode(archive.getvalue()).decode()))
    try:compile(remote,'remote.py','exec')
    except SyntaxError as error:raise RuntimeError(f'LAUNCH_SYNTAX:{error.lineno}:{error.msg}') from None
    r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
    (local/'launch-response.txt').write_text(r.stdout+r.stderr,encoding='utf-8')
    print(r.stdout);print(r.stderr);r.check_returncode()


if __name__=='__main__':main()
