"""Bounded acceptance controller; user startup documentation lists each command separately."""
import datetime,hashlib,json,os,shlex,shutil,subprocess,sys,time,traceback,urllib.request
from pathlib import Path

IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'

def run(root):
    root=Path(root).resolve();source=root/'source';service=root/'service'
    job=json.loads((source/'job.json').read_bytes());venv=root/'venv';entry=root/'dcat'
    host=container=monitor=None;container_name='dcat-q38-'+root.name
    status=dict(status='PREPARING',started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),job=job)
    deadline=time.monotonic()+6900
    def save(phase):
        if phase.startswith('RUNNING:') or phase in ('READY_RUNNING_DEMOS','ITEM_FINISHED'):status['status']='RUNNING'
        status.update(phase=phase,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (root/'state.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    def wait_path(path,seconds,processes):
        end=min(deadline,time.monotonic()+seconds)
        while time.monotonic()<end:
            if path.exists():return
            if any(p.poll() is not None for p in processes):raise ValueError('PROCESS_EXIT_BEFORE:'+path.name)
            time.sleep(2)
        raise TimeoutError('TIMEOUT:'+path.name)
    try:
        if shutil.disk_usage('/home').free<15*1024**3:raise ValueError('HOME_FREE_BELOW_15_GIB')
        if Path('/run/dcatpfi/current/index.json').exists():raise ValueError('EXISTING_FIXED_INDEX_PRESERVED')
        manifest=json.loads((source/'manifest.json').read_bytes())
        for name,item in manifest.items():
            raw=(source/name).read_bytes()
            if len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('INPUT_SHA:'+name)
        subprocess.run([sys.executable,'-m','venv',str(venv)],check=True)
        wheels=sorted((source/'wheels').glob('*.whl'));assert len(wheels)==4
        subprocess.run([str(venv/'bin/python'),'-m','pip','install','--no-index','--no-deps','--no-compile',*[str(p) for p in wheels]],check=True)
        entry.mkdir();wrapper='#!'+str(venv/'bin/python')+'\n'
        (entry/'dcat').write_text(wrapper+"import sys\nfrom pathlib import Path\nfrom dcatpfi_tools.legacy_entry import main\nraise SystemExit(main([str(Path(__file__).with_name('cfe.cnf')),*sys.argv[1:]]))\n")
        (entry/'dcat').chmod(0o755)
        (entry/'dcatpfi-registry').write_text(wrapper+'from dcatpfi_tools.registry import main\nraise SystemExit(main())\n');(entry/'dcatpfi-registry').chmod(0o755)
        actions=['install_formal_l3','install_persistent_runtime','register_persistent_site','register_external_site','configure_product_profiles','product_binding_rpc','optional_effect_measurement']
        actions+=['qwen38.'+a for a in ('bootstrap','configure','select','audit','formal_audit','capture_start','capture_stop','boundary','canary_start','canary_end','finish','environment_audit','cleanup')]
        native={k:'/release/native/'+v for k,v in dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items()}
        registry_sha=hashlib.sha256((source/'formal-registry.json').read_bytes()).hexdigest()
        policy=dict(schema='demoncat.deployment.policy.v1',source='BLUE_COMBINATION',operators={'product-acceptance':actions,'v2-example':actions},
                    product_operator='product-acceptance',persistent_operator='v2-example',physical_cards=[2,5],
                    registry=dict(path='/release/formal-registry.json',expected_sha256=registry_sha,native_paths=native))
        policy_path=root/'startup-policy.json';policy_path.write_text(json.dumps(policy,indent=2)+'\n');policy_path.chmod(0o600)
        policy_sha=hashlib.sha256(policy_path.read_bytes()).hexdigest()
        port=18947
        command=['vllm','serve','/model','--served-model-name','acceptance','--host','127.0.0.1','--port',str(port),
            '--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp','--enforce-eager',
            '--no-enable-prefix-caching','--no-async-scheduling','--enable-chunked-prefill','--max-num-batched-tokens','8192','--max-model-len','8192',
            '--max-num-seqs','8' if job['profile']=='text_1024_batch8_tokens4' else '1','--block-size','128','--gpu-memory-utilization','0.8',
            '--seed','42','--trust-remote-code','--worker-extension-cls','demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension']
        visual=job['profile']=='vision_deterministic_64_tokens4'
        command+=['--limit-mm-per-prompt',json.dumps(dict(image=int(visual),video=0))]
        if visual:command+=['--mm-processor-cache-gb','0','--mm-encoder-tp-mode','weights','--mm-processor-kwargs','{"min_pixels":4096,"max_pixels":16384}']
        launch='set -eu\nexport PYTHONPATH=\nsource /usr/local/Ascend/cann/set_env.sh\nunset ASCEND_RT_VISIBLE_DEVICES\npython -m pip install --no-index --no-deps --no-compile --target /opt/dcat-r2 /release/wheels/*.whl\nexport PYTHONPATH=/opt/dcat-r2:${PYTHONPATH:-}\n'
        launch+='python -c '+shlex.quote("import importlib.metadata,json; print('INSTALLED_SOFTWARE='+json.dumps({n:importlib.metadata.version(n) for n in ('vllm','vllm-ascend','torch','torch-npu','demoncatpfi','demoncat-worker-extension')}))")+'\n'
        # The container's vllm console script retains the framework interpreter;
        # PYTHONPATH contains installed product files only.
        launch+='exec '+shlex.join(command)+'\n'
        (root/'vllm-command.sh').write_text(launch)
        args=['docker','run','--runtime','runc','--name',container_name,'--label','dcat.task=q38-full','--network','host','--cpus','12','--memory','64g','--shm-size','4g']
        for dev in ('davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc'):args+=['--device','/dev/'+dev]
        mounts=[(source,'/release','ro'),('/home/models/Eco-Tech/Qwen3.8-27B-w8a8','/model','ro'),(root/'vllm-command.sh','/launch.sh','ro'),(policy_path,'/startup-policy.json','ro'),
                ('/usr/local/Ascend/driver','/usr/local/Ascend/driver','ro'),('/usr/local/dcmi','/usr/local/dcmi','ro'),('/dev/null','/etc/ld.so.preload','ro'),('/usr/local/sbin/npu-smi','/usr/local/bin/npu-smi','ro')]
        if job['kind']=='8k':
            (root/'row6-evidence').mkdir();mounts.append((root/'row6-evidence','/row6-evidence','rw'))
        for lib,sha in [('libascendcl.so','123d67c313f743e5d6f2e856f40c24d5edac376975cf0a7a1019e079b4171480'),('libruntime.so','7bc2b610dff552df2f114c95701156b4aba43ffcba24e06e3c249e1cf57bbc21')]:
            p=Path('/home/dcat-q38-full-20261201/manual-mapped-runtime')/lib
            assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
            mounts.append((p,'/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/'+lib,'ro'))
        for src,dst,mode in mounts:args+=['-v',str(src)+':'+dst+':'+mode]
        env=dict(PYTHONDONTWRITEBYTECODE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_ALLOW_INSECURE_SERIALIZATION='1',VLLM_HOST_IP='127.0.0.1',GLOO_SOCKET_IFNAME='lo',
            HCCL_CONNECT_TIMEOUT='120',HCCL_EXEC_TIMEOUT='120',OMP_NUM_THREADS='4',TASK_QUEUE_ENABLE='0',VLLM_SERVER_DEV_MODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
            DCAT_DEPLOYMENT_POLICY='/startup-policy.json',DCAT_DEPLOYMENT_POLICY_SHA256=policy_sha,DCAT_V2_KV_PAGE_PROBE='1',DCAT_V2_KV_PRODUCT='1')
        if job['kind']=='8k':env['BLUE_ROW6_EVIDENCE']='/row6-evidence'
        for k,v in env.items():args+=['-e',k+'='+v]
        args+=['--entrypoint','bash',IMAGE,'/launch.sh']
        (root/'launch.json').write_text(json.dumps(dict(container=args,vllm=command,env=env),indent=2)+'\n')
        monitor=subprocess.Popen([sys.executable,'-S',str(source/'exclusive_window.py'),str(root),'7000'],stdout=(root/'isolation.log').open('w'),stderr=subprocess.STDOUT)
        save('ISOLATION_STARTED');time.sleep(6)
        if monitor.poll() is not None:raise ValueError('ISOLATION_STOPPED')
        container=subprocess.Popen(args,stdout=(root/'vllm.log').open('w'),stderr=subprocess.STDOUT);save('VLLM_STARTING')
        end=time.monotonic()+600
        while time.monotonic()<end:
            if container.poll() is not None:raise ValueError('VLLM_START_FAILED')
            try:
                with urllib.request.urlopen('http://127.0.0.1:'+str(port)+'/health',timeout=2):break
            except Exception:time.sleep(2)
        else:raise TimeoutError('VLLM_HEALTH_TIMEOUT')
        if job['kind']=='8k':
            # Read-only tokenizer identity/count proof from the installed instance.
            code="""import hashlib,json,pathlib
from transformers import AutoTokenizer
ids=json.loads(pathlib.Path('/release/long-prompt.json').read_bytes())
t=AutoTokenizer.from_pretrained('/model',trust_remote_code=True)
text=t.decode(ids);again=t.encode(text,add_special_tokens=False)
assert len(ids)==4608 and again==ids,'TOKENIZER_ROUNDTRIP_FAILED'
files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in pathlib.Path('/model').glob('*token*') if p.is_file()}
print(json.dumps(dict(tokenizer_class=type(t).__module__+'.'+type(t).__qualname__,tokenizer_files=files,input_tokens=len(ids),roundtrip_exact=again==ids,decoded_text_sha256=hashlib.sha256(text.encode()).hexdigest())))
"""
            checked=subprocess.run(['docker','exec',container_name,'python','-c',code],capture_output=True,text=True,timeout=120)
            (root/'tokenizer-proof.stderr').write_text(checked.stderr)
            if checked.returncode:raise ValueError('TOKENIZER_PROOF_FAILED:'+checked.stderr[-2000:])
            proof=json.loads(checked.stdout.strip().splitlines()[-1])
            (root/'tokenizer-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
        config=dict(mechanisms=job['mechanisms'],profile=job['profile'],registry_path=str(source/'formal-registry.json'),registry_sha256=registry_sha,
            api_base='http://127.0.0.1:'+str(port),served_model_name='acceptance',operator='product-acceptance',persistent_operator='v2-example',
            native_library=native['postwrite'],native_sha256=policy['registry'] and json.loads((source/'formal-registry.json').read_bytes())['native_sha256']['postwrite'])
        if visual:config.update(image_path=str(source/'image.png'),image_sha256=hashlib.sha256((source/'image.png').read_bytes()).hexdigest())
        config_path=root/'host-config.json';config_path.write_text(json.dumps(config,indent=2)+'\n');config_path.chmod(0o600)
        host_args=[str(venv/'bin/dcatpfi-host'),'--config',str(config_path),'--config-sha256',hashlib.sha256(config_path.read_bytes()).hexdigest(),'--evidence-root',str(service)]
        (root/'host-command.json').write_text(json.dumps(host_args)+'\n')
        hostenv={k:v for k,v in os.environ.items() if k!='PYTHONPATH' and not k.startswith(('DCAT','DEMONCAT'))}
        host=subprocess.Popen(host_args,env=hostenv,stdout=(root/'host.log').open('w'),stderr=subprocess.STDOUT);save('HOST_STARTING')
        wait_path(service/'ready.json',600,[host,container])
        # Deliberately preserve and exercise unrelated legacy duplicate sections.
        old=b'[ai_model_inj]\npath=old-one.sh\n[ai_model_inj]\npath=old-two.sh\n'
        (entry/'cfe.cnf').write_bytes(old+(service/'cfe.cnf').read_bytes());save('READY_RUNNING_DEMOS')
        listenv=dict(hostenv);listenv['PATH']=str(entry)+':'+str(venv/'bin')+':'+listenv.get('PATH','')
        with (root/'duplicate-cfe-list.stdout').open('wb') as out, (root/'duplicate-cfe-list.stderr').open('wb') as err:
            listed=subprocess.run([str(entry/'dcat'),'list fault'],env=listenv,stdout=out,stderr=err,timeout=min(300,int(deadline-time.monotonic())))
        if listed.returncode:raise ValueError('DUPLICATE_CFE_LIST_FAILED:'+str(listed.returncode))
        # Same installed HTTP path, no injection: short generation must not inherit min_tokens=4.
        short=[]
        for tokens in (1,2,3):
            payload=json.dumps(dict(model='acceptance',prompt='Count from one to ten.',temperature=0,seed=42,max_tokens=tokens))
            response=subprocess.run(['curl','--silent','--show-error','--fail','--unix-socket','/run/dcatpfi/current/inference.sock',
                '-H','Content-Type: application/json','--data-binary',payload,'http://localhost/v1/completions'],capture_output=True,timeout=180)
            (root/('short-'+str(tokens)+'.json')).write_bytes(response.stdout)
            (root/('short-'+str(tokens)+'.stderr')).write_bytes(response.stderr)
            assert response.returncode==0,('SHORT_TOKEN_HTTP_FAILED',tokens,response.stderr)
            body=json.loads(response.stdout);assert body['usage']['completion_tokens']==tokens,('SHORT_TOKEN_COUNT',tokens,body)
            short.append(dict(max_tokens=tokens,completion_tokens=body['usage']['completion_tokens'],sha256=hashlib.sha256(response.stdout).hexdigest()))
        (root/'short-tokens.json').write_text(json.dumps(dict(status='PASSED',cases=short),indent=2)+'\n')
        results=[]
        for item in job['demos']:
            remain=int(deadline-time.monotonic())
            if remain<300:raise TimeoutError('WINDOW_NO_TIME_FOR_NEXT_ITEM')
            demo_path=source/('special_demo.py' if job['kind'] in ('batch','8k','communication') else 'demo.py')
            args=[str(venv/'bin/python'),str(demo_path),str(item['row']),'--entry',str(entry/'dcat'),'--python',str(venv/'bin/python'),
                '--output',str(root/('row-'+str(item['row'])+'-'+item['mechanism'].replace('.','_'))),'--mechanism',item['mechanism'],'--profile',job['profile']]
            if item.get('no_measure'):args+=['--no-measure']
            save('RUNNING:'+item['mechanism'])
            p=subprocess.run(args,stdout=(root/('demo-'+str(len(results))+'.log')).open('w'),stderr=subprocess.STDOUT,timeout=min(remain,2000),env=hostenv)
            results.append(dict(row=item['row'],mechanism=item['mechanism'],exit_code=p.returncode));status['demos']=results;save('ITEM_FINISHED')
            if p.returncode:raise ValueError('DEMO_FAILED:'+item['mechanism'])
        (service/'host-complete.json').write_text(json.dumps(dict(status='PASSED'))+'\n')
        if host.wait(timeout=90):raise ValueError('HOST_FINAL_AUDIT_FAILED')
        status['status']='PASSED_AWAIT_INDEPENDENT_REVIEW';save('COMPLETE')
    except BaseException:
        status.update(status='FAILED',error=traceback.format_exc());save('FAILED')
    finally:
        if host is not None and host.poll() is None:
            (service/'host-complete.json').write_text(json.dumps(dict(status='FAILED'))+'\n')
            try:host.wait(timeout=90)
            except subprocess.TimeoutExpired:host.terminate();host.wait(timeout=15)
        if container is not None and container.poll() is None:
            subprocess.run(['docker','stop','--time','120',container_name],timeout=140)
            container.wait(timeout=20)
        (root/'release').write_text(datetime.datetime.now(datetime.timezone.utc).isoformat())
        if monitor is not None:
            try:monitor.wait(timeout=45)
            except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=15)
        status.update(isolation_removed=monitor is None or monitor.poll() is not None,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save('WINDOW_CLOSED')
        (root/'summary.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    return status

if __name__=='__main__':run(sys.argv[1])
