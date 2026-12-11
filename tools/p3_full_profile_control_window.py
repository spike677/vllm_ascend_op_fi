"""P2 daily R1 controller; no contract bind/capture, immutable candidate bytes."""
import datetime
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request

BASE=Path('/home/dcat-q38-full-20261201')
CANDIDATE=BASE/'daily-r1-20261209/candidate'
SHA='939dec1d9c596ab7d85bcf66f581cb94b0501609a324e53f46219bbef7e4922b'
IMAGE='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
PORT=19596


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def load_measurement(directory):
    """Use the same import order during device-free preflight and execution."""
    import importlib.util
    directory=Path(directory)
    sources=json.loads((directory/'measurement-manifest.json').read_bytes())
    order=('b3_effect_batch.py','b3_effect_policy.py','b3_effect.py')
    assert set(sources)==set(order),'MEASUREMENT_TOOL_SET'
    for filename,expected in sources.items():
        assert digest(directory/filename)==expected,'MEASUREMENT_TOOL_SHA:'+filename
    for filename in order:
        qualified='dcatpfi_tools.'+('p2_measure' if filename=='b3_effect.py' else Path(filename).stem)
        spec=importlib.util.spec_from_file_location(qualified,directory/filename)
        module=importlib.util.module_from_spec(spec);sys.modules[qualified]=module;spec.loader.exec_module(module)
    assert len(module.QUESTIONS)==4
    return module.Measure,sources


def answers(rows):
    return [[(c['index'],c.get('text'),c.get('message')) for c in row['choices']] for row in rows]


def compare_catalogues(before,after,registry,*,members):
    rows=[]
    assert sorted(r['rank'] for r in before['ranks'])==sorted(r['rank'] for r in after['ranks'])==sorted(members)
    for old,new in zip(sorted(before['ranks'],key=lambda r:r['rank']),sorted(after['ranks'],key=lambda r:r['rank'])):
        a=old['value'];b=new['value'];assert set(a['recipes'])==set(b['recipes'])==set(registry)
        for name,definition in registry.items():
            left=a['recipes'][name];right=b['recipes'][name]
            target_same=left.get('targets')==right.get('targets')
            fields={k:dict(old=left.get(k),new=right.get(k)) for k in ('supported','reason','targets') if left.get(k)!=right.get(k)}
            rows.append(dict(rank=new['rank'],public_name=definition['public_name'],internal_name=name,
                             targets_equal=target_same,differences=fields,
                             old_state=a.get('shared_contracts',{}).get('name_states',{}).get(definition['public_name']),
                             new_state=b.get('shared_contracts',{}).get('name_states',{}).get(definition['public_name'])))
    allowed=[{n for n,v in r['value']['shared_contracts']['public_names'].items() if v['allowed']} for r in after['ranks']]
    assert allowed and all(a==allowed[0] for a in allowed),'ALL_RANK_CATALOGUE_DISAGREES'
    return dict(public_names=len({r['public_name'] for r in rows}),internal_recipes=len(registry),rows=rows,
                automatically_opened_names=sorted(allowed[0]),automatically_opened_count=len(allowed[0]),
                per_name_product_code_added=False,qualification_granted=False)


def verify_cycle(stages,query,audits,group='r1',name=None,verification=None,*,members):
    assert stages['baseline']==stages['restored'],'SAME_INSTANCE_RESTORATION_DIFFERS'
    assert len(stages['baseline'])==len(stages['fault'])==16,'REQUEST_SET_INCOMPLETE'
    assert any(a!=b for a,b in zip(stages['baseline'],stages['fault'])),'NO_EFFECT'
    assert sorted(r['rank'] for r in query['ranks'])==sorted(members),'QUERY_RANK_SET'
    if group=='r1':
        from daily_result_policy import targets
        targets(query,verification or dict(status='HIT_AND_CONSUMER_PROVEN'))
    else:
        from daily_group_cases import check_counts
        check_counts(group,name,query,stages['fault'],members=members)
    assert sorted(r['rank'] for r in audits)==sorted(members),'AUDIT_RANK_SET'


def run(number, profile="qwen4", with_measure=False, requested_names=None, group='r1', revision='daily-r1-20261209', manifest=SHA, model='qwen38', prefix_cache=False):
    global IMAGE,CANDIDATE,SHA
    require_revision=revision.replace("-","").isalnum() and revision==revision.lower()
    assert require_revision and len(manifest)==64 and set(manifest)<=set("0123456789abcdef"),"CANDIDATE_ARGUMENT_INVALID"
    CANDIDATE=BASE/(revision+"-daily-install-r3")/"candidate";SHA=manifest
    assert profile in ("qwen4","026")
    assert revision not in ('p3-core-r7-20261210','p3-core-r7b-20261210'),'WITHDRAWN_RANGE_POLICY_CANDIDATE'
    assert group in ('r1','variants','roles','isolated','kv_batch','weights','logits','communication','attention'),'DAILY_PROFILE_NOT_WIRED'
    if profile=="026":IMAGE="sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702"
    from p3_model_window import select,configure_args,record
    model_path=select(model,profile,requested_names)
    import fcntl
    assert number.startswith('w') and number[1:].isdigit()
    root=BASE/'daily-20261209'/number;root.mkdir(parents=True,exist_ok=False)
    name='dcat-daily-'+number;start=time.monotonic();stopped={};done=threading.Event();process=None;watcher=None
    lock=threading.RLock();state=dict(status='PRECHECK',started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        container=name,source_manifest_sha256=SHA,candidate=revision,profile=profile,model=model,window_closed=False,isolation_removed=False,
        max_window_seconds=7200,fault_active=False,completed=[],failed_items=[],cards=[2,5],measure_validation4=with_measure,group=group,prefix_caching=prefix_cache)
    def save(status=None,**kw):
        with lock:
            if status is not None:state['status']=status
            state.update(kw,heartbeat=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start)
            write(root/'state.json',state)
    def command(cmd,label,timeout=60):
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
        (root/label).write_text(r.stdout+r.stderr);return r
    def isolate(initial=False):
        ids=subprocess.check_output(['docker','ps','-q'],text=True).split()
        if not ids:return
        from p3_docker_inventory import inspect_listed
        inventory,vanished=inspect_listed(ids)
        if vanished:
            with (root/'inventory-races.jsonl').open('a') as log:
                log.write(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),vanished=vanished,action='SKIP_ALREADY_REMOVED'))+'\n')
        for item in inventory:
            cards={d['PathOnHost'] for d in item['HostConfig'].get('Devices',[]) or [] if d['PathOnHost'].startswith('/dev/davinci') and d['PathOnHost'][12:].isdigit()}
            if not cards or not cards.issubset({'/dev/davinci2','/dev/davinci5'}) or item['Name'].lstrip('/')==name:continue
            top=subprocess.run(['docker','top',item['Id'],'-eo','pid,comm,args'],capture_output=True,text=True,timeout=15).stdout
            if '/opt/pt-atk/bin/atk task ' not in top and not item['Name'].lstrip('/').lower().startswith(('atk_','atk-','ttk_','ttk-')):continue
            cid=item['Id']
            # Full startup facts stay in the private evidence directory; never
            # print environment values or copy them into the public report.
            snap=root/('atk-inspect-'+cid[:12]+'.json')
            if not snap.exists():write(snap,item);snap.chmod(0o600)
            stopped.setdefault(cid,dict(name=item['Name'],devices=sorted(cards),initial=initial,inspect_sha256=digest(snap)))
            subprocess.run(['docker','stop','-t','20',cid],check=True,capture_output=True,timeout=40)
            write(root/'isolated-containers.json',stopped)
    def watch():
        while not done.wait(5):
            try:
                if time.monotonic()-start>7200 or (root/'STOP').exists():raise RuntimeError('WINDOW_LIMIT_OR_OWNER_STOP')
                isolate();save()
            except BaseException as error:
                save('STOPPING',watch_error=repr(error))
                command(['docker','stop','-t','20',name],'watch-stop.txt',40);return
    sys.path[:0]=[str(CANDIDATE/'source/experiments/v11_20261206'),str(CANDIDATE/'source')]
    import contract_readonly_window as w
    import contract_b_module_window as m
    import contract_b_quant_cases as q
    from contract_foundation_window import zero
    from fault_injection.b3.entry_contract_catalog import REGISTRY
    if with_measure:
        directory=Path(__file__).resolve().parent
        Measure,sources=load_measurement(directory)
        write(root/'measurement-tool-identity.json',dict(files=sources,scope='HOST_ONLY_SCORING_TOOL',worker_candidate_unchanged=True))
    w.ROOT=root;w.CANDIDATE=CANDIDATE;w.PORT=PORT;w.CONTAINER=name;w.START=start;w.STATE=state;w.state=save
    helper_dir=Path(__file__).resolve().parent
    helper_hashes=json.loads((helper_dir/'helper-manifest.json').read_bytes())
    for rel,expected in helper_hashes.items():assert digest(helper_dir/rel)==expected,'CONTROLLER_HELPER_SHA:'+rel
    write(root/'controller-identity.json',dict(controller_sha256=digest(__file__),helpers=helper_hashes))
    if group in ('r1','variants','roles','isolated','kv_batch'):names=tuple(m.NAMES)+tuple(q.NAMES)
    else:
        import daily_group_cases as grouped
        names=grouped.names(group)
    if requested_names is not None:
        allowed={v['public_name'] for v in REGISTRY['recipes'].values()} if group in ('roles','isolated','variants','kv_batch') else set(names)
        assert requested_names and len(set(requested_names))==len(requested_names) and set(requested_names)<=allowed,'UNKNOWN_OR_DUPLICATE_CASE'
        # Role trials select their actual request through the sealed validation
        # profile. Public role names are not keys in the old 21-case originals.
        if group not in ('roles','isolated','variants','kv_batch'):names=tuple(requested_names)
    save(planned_names=list(names),remaining_names=list(names),measure_validation4=with_measure)
    def control(action):
        value=w.request('/b3/control',dict(action=action),timeout=180);w.save(action+'-last.json',value)
        assert value['exit_code']==0,(action,value)
        return value
    def control_cli(folder,verb,public):
        try:return m.cli(folder,verb,public)
        except AssertionError as error:
            path=Path(folder)/(verb+'.json')
            receipt=json.loads(path.read_bytes()) if path.exists() else {}
            response=receipt.get('response',{})
            reason=response.get('code') or str(error) or response.get('verification',{}).get('status') or 'CONTROL_RECEIPT_INVALID'
            raise ValueError('DAILY_CONTROL_'+verb.upper()+':'+str(reason)+':exit='+str(response.get('exit_code'))) from error
    def run_case(public,record):
        folder=root/'items'/public.replace('.','_');folder.mkdir(parents=True)
        stages={};active=False;capturing=False;snapshots=None
        capture='module_contract' if public in m.NAMES else 'quant_contract'
        stop_capture=m.stop_capture if public in m.NAMES else q.stop_capture
        save('ITEM_RUNNING',item=public,phase='baseline',injection_attempted=False,clean_failed=False)
        control_cli(folder,'show',public)
        stages['baseline']=[v for i,body in enumerate(record['requests']) for v in q.generate(folder/'baseline',str(i),body)]
        measurement=None;effect=dict(status='PENDING_VALIDATION4')
        if with_measure:
            measurement=Measure('http://127.0.0.1:'+str(PORT),folder/'effect-validation4',public)
            save(phase='effect_baseline');write(folder/'effect-baseline.json',measurement.run('baseline'))
        try:
            save('ITEM_RUNNING',item=public,phase='inject',injection_attempted=True)
            enabled=control_cli(folder,'inject',public);active=True;save(fault_active=True)
            from daily_result_policy import verification as check_verification
            check_verification(enabled['verification'])
            if group=='weights':
                snapshots=m.rpc('parameter_snapshot_state')
                write(folder/'physical-fault-snapshots.json',snapshots)
            stages['fault']=q.flatten_output(enabled['verification']['fault']['output'])
            stages['fault']+=q.generate(folder/'fault','1',record['requests'][1])
            for i,body in enumerate(record['requests'][2:],2):
                save(phase='fault',case=i);stages['fault']+=q.generate(folder/'fault',str(i),body)
            if measurement:
                save(phase='effect_fault');write(folder/'effect-fault.json',measurement.run('measure'))
            query=control_cli(folder,'query',public)
        except BaseException as error:
            write(folder/'execution-first-error.json',dict(error=type(error).__name__+':'+str(error),phase=state.get('phase')))
            raise
        finally:
            if capturing:
                w.save(public.replace('.','_')+'-failure-capture.json',m.rpc(capture+'_stop'))
            if active:
                try:
                    cleaned=control_cli(folder,'clean',public)
                    if group=='weights':grouped.check_physical_restoration(group,snapshots,cleaned)
                    save(fault_active=False)
                except BaseException as error:
                    save(clean_failed=True)
                    write(folder/'clean-first-error.json',dict(error=repr(error)))
                    raise
        save(phase='restored')
        stages['restored']=[v for i,body in enumerate(record['requests']) for v in q.generate(folder/'restored',str(i),body)]
        if measurement:
            save(phase='effect_restored');effect=measurement.run('report');write(folder/'effect-report.json',effect)
        audit=m.rpc('audit');zero(audit);w.save(str(folder.relative_to(root))+'/audit.json',audit)
        verify_cycle(stages,query,audit,group,public,enabled['verification'],members=members)
        result=dict(status='PASSED',stages=stages,same_instance_bitwise_restored=True,all_rank_audit_zero=True,
            cross_image_c22={s:dict(equal=stages[s]==record['stages'][s],
                different_choices=[i for i,(a,b) in enumerate(zip(stages[s],record['stages'][s])) if a!=b]) for s in stages},
            source_manifest_sha256=SHA,qualification_granted=False,
            effect_validation4=effect,consumer_verification=enabled['verification']['status'],
            consumer_warning_code=enabled['verification'].get('code'),
            per_rank_targets=[dict(rank=r['rank'],targets=r['value']['targets'],warnings=r['value'].get('warnings',[])) for r in query['ranks']],
            answer_changed=answers(stages['baseline'])!=answers(stages['fault']))
        w.save(str(folder.relative_to(root))+'/review.json',result)
        state['completed'].append(public);save('ITEM_PASSED',item=public)
    def failed_item(public,record,first):
        folder=root/'items'/public.replace('.','_');folder.mkdir(parents=True,exist_ok=True)
        failure=dict(name=public,first_error=type(first).__name__+':'+str(first),phase=state.get('phase'),continued=False)
        if (folder/'execution-first-error.json').exists():
            earlier=json.loads((folder/'execution-first-error.json').read_bytes())
            failure.update(first_error=earlier['error'],phase=earlier['phase'],outer_error=repr(first))
        write(folder/'first-error.json',failure)
        try:
            audits=m.rpc('audit');w.save(str(folder.relative_to(root))+'/failure-audit-before.json',audits)
            assert not state.get('clean_failed'),'STANDARD_CLEAN_FAILED_NO_RETRY'
            assert sorted(r['rank'] for r in audits)==sorted(members),'AUDIT_RANK_SET'
            owners={r['value'].get('audit',r['value'])['owner'] for r in audits}
            assert len(owners)==1,'RANK_OWNER_UNKNOWN'
            if owners!={None}:w.save(str(folder.relative_to(root))+'/failure-clean.json',control('clean'))
            audits=m.rpc('audit');zero(audits)
            if state.get('injection_attempted'):
                baseline=[json.loads((folder/'baseline'/(str(i)+'.review.json')).read_bytes())['result'] for i in range(len(record['requests']))]
                baseline=[v for rows in baseline for v in rows]
                restored=[v for i,body in enumerate(record['requests']) for v in q.generate(folder/'failure-restored',str(i),body)]
                assert restored==baseline,'FAILURE_RECOVERY_NOT_PROVEN'
            else:
                # No inject was attempted, so a show/baseline error must not
                # invent a missing restoration baseline or claim corruption.
                q.generate(folder/'failure-health','0',record['requests'][0])
                failure['no_injection_attempted']=True
            zero(m.rpc('audit'))
            with urllib.request.urlopen('http://127.0.0.1:%s/health'%PORT,timeout=15) as response:assert response.status==200
            failure.update(continued=True,recovery_proven=True);state['failed_items'].append(public)
            save('ITEM_FAILED_RECOVERED',fault_active=False,item=public)
        except BaseException as error:
            failure.update(recovery_required=True,recovery_error=repr(error));write(folder/'first-error.json',failure)
            save('RECOVERY_REQUIRED',recovery_required=True)
            raise RuntimeError('SHARED_RECOVERY_STOP:'+failure['first_error']) from first
        write(folder/'first-error.json',failure)
    def restart_for_recovery(folder,stop_only=False):
        nonlocal process
        target=root/folder;target.mkdir(parents=True,exist_ok=True)
        old=json.loads((root/'installed-identity.json').read_bytes())
        write(target/'installed-before.json',old)
        stopped_result=command(['docker','stop','-t','30',name],str(target.relative_to(root)/'stop.txt'),60)
        assert stopped_result.returncode==0,'REBUILD_OLD_INSTANCE_STOP_FAILED'
        if process is not None:process.wait(timeout=30)
        if stop_only:return dict(paused=True)
        assert shutil.disk_usage('/home').free>=10*1024**3,'HOME_FREE_BELOW_10_GIB'
        assert 7200-(time.monotonic()-start)>=900,'REBUILD_WINDOW_BUDGET_EXHAUSTED'
        save('REBUILDING_INSTANCE',phase='state_recovery',fault_active=False)
        with (root/'server.log').open('a') as log:
            process=subprocess.Popen(['docker','start','-a',name],stdout=log,stderr=subprocess.STDOUT)
        for _ in range(150):
            assert process.poll() is None,'REBUILT_SERVER_EXITED'
            try:
                with urllib.request.urlopen('http://127.0.0.1:%s/health'%PORT,timeout=5) as response:
                    if response.status==200:break
            except (OSError,TimeoutError):pass
            save();time.sleep(5)
        else:raise RuntimeError('REBUILT_SERVER_START_TIMEOUT')
        new=json.loads((root/'installed-identity.json').read_bytes())
        write(target/'installed-after.json',new)
        assert old==new,'REBUILD_INSTALLED_OR_MODEL_IDENTITY_CHANGED'
        return dict(old_instance_stopped=True,all_groups_recreated=True,
            source_manifest_sha256=SHA,model_artifact_manifest_sha256=new['model_artifact_manifest_sha256'])
    w.restart_for_recovery=restart_for_recovery
    try:
        guard=open('/tmp/dcat-b3-cards-2-5.lock','w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert shutil.disk_usage('/home').free>=10*1024**3,'HOME_FREE_BELOW_10_GIB'
        record(model,root)
        assert digest(CANDIDATE/'source-manifest.json')==SHA
        for rel,h in json.loads((CANDIDATE/'source-manifest.json').read_bytes()).items():assert digest(CANDIDATE/'source'/rel)==h,rel
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            sock.bind(('127.0.0.1',PORT))
        isolate(initial=True);time.sleep(3)
        npu=command(['npu-smi','info'],'npu-before.txt').stdout
        assert all('No running processes found in NPU %s'%i in npu for i in (2,5)),'NPU_NOT_IDLE'
        from p3_request_originals import load as load_request_originals
        all_records=(load_request_originals(helper_dir)
                     if group in ('r1','variants','roles','isolated','kv_batch') else grouped.originals(group))
        records={n:all_records[n] for n in names};w.save('c22-originals.json',records)
        first=dict(records[names[0]]['requests'][0]);first.pop('return_token_ids',None)
        profiles={'text':dict(endpoint='completion',timeout_seconds=120,request=first)}
        if group in ('r1','variants','roles','isolated','kv_batch'):
            batch=dict(all_records['quant.batch_scale_crowding']['requests'][0]);batch.pop('return_token_ids',None)
            profiles['b8']=dict(endpoint='completion',timeout_seconds=120,request=batch)
        selected={v['public_name']:k for k,v in REGISTRY['recipes'].items() if v['public_name'] in names}
        validation=dict(schema='dcat.inject-validation.v1',profiles=profiles,
            recipes={selected[n]:'b8' if records[n]['batch'] else 'text' for n in names})
        import p3_role_profiles
        validation_sha=p3_role_profiles.configure(root,all_records,REGISTRY['recipes'],window_policy=True,selected_names=requested_names,kv_batch=group=='kv_batch')
        native=BASE/'b2-screenshot-r2-20261205/release/native/libdcat_postwrite.so'
        assert digest(native)==p3_role_profiles.NATIVE_SHA,'NATIVE_ARTIFACT_CHANGED'
        save(role_only=True,planned_names=[],remaining_names=[])

        args=['--model','/model','--served-model-name','acceptance','--host','127.0.0.1','--port',str(PORT),
            '--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp',
            '--enforce-eager','--enable-prefix-caching' if prefix_cache else '--no-enable-prefix-caching','--limit-mm-per-prompt','{"image":1,"video":0}','--max-model-len','8192',
            '--max-num-seqs','8','--max-num-batched-tokens','8192','--gpu-memory-utilization','0.8','--seed','42',
            '--trust-remote-code','--worker-extension-cls','demoncat.runtime.vllm_ascend.worker_extension.b3_extension.B3Extension']
        if prefix_cache:args.append('--enable-prompt-tokens-details')
        shell='''set -euo pipefail
unset LD_PRELOAD ASCEND_RT_VISIBLE_DEVICES VLLM_BATCH_INVARIANT DCAT_V11_CONTRACT_AUTHORITY
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_HOST_IP=127.0.0.1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 GLOO_SOCKET_IFNAME=lo HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_SERVER_DEV_MODE=1 VLLM_USE_V2_MODEL_RUNNER=1
export DCAT_B3_AUTHORITY=dedicated-candidate DCAT_B3_MODE=daily DCAT_B3_PORT=19596
export DCAT_B3_NATIVE_LIBRARY=/native/libdcat_postwrite.so DCAT_B3_NATIVE_SHA256=d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274
export DCAT_IMAGE_DIGEST='''+IMAGE+'''
export DCAT_B3_VALIDATION_CONFIG=/evidence/validation.json DCAT_B3_VALIDATION_SHA256='''+validation_sha+'''
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
python -m pip install --no-index --no-deps --no-compile /base/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
python -P /candidate/source/experiments/v11_20261206/rc1_identity.py /candidate /model /evidence/installed-identity.json
export DCAT_ENVIRONMENT_IDENTITY=/evidence/installed-identity.json
export DCAT_ENVIRONMENT_IDENTITY_SHA256=$(sha256sum "$DCAT_ENVIRONMENT_IDENTITY" | cut -d' ' -f1)
export DCAT_MODEL_ARTIFACT_MANIFEST_SHA256=$(python -P -c 'import json; print(json.load(open("/evidence/installed-identity.json"))["model_artifact_manifest_sha256"])')
cd /tmp
exec python -P -m dcatpfi_tools.b3_serve "$@"
'''
        if model in ('v2lite','glm'):
            shell=shell.replace('cd /tmp\n', 'python -P /helpers/p3_model_tokenizer.py /model /evidence\nexport DCAT_B3_VALIDATION_SHA256=$(sha256sum /evidence/validation.json | cut -d\' \' -f1)\ncd /tmp\n')
        if profile=='026':shell=shell.replace('VLLM_USE_V2_MODEL_RUNNER=1','VLLM_USE_V2_MODEL_RUNNER=0')
        args=configure_args(args,model)
        args,shell=p3_role_profiles.configure_kv_window(args,shell,requested_names,model=model)
        hccl=BASE/p3_role_profiles.HCCL_RELATIVE
        shell,hccl_mounts=p3_role_profiles.configure_native_collective(shell,requested_names,hccl,
            digest(hccl) if requested_names==['comm.allreduce_quant.native'] else None)
        (root/'launch.sh').write_text(shell)
        launch=['docker','run','--runtime','runc','--name',name,'--label','owner=demoncat','--label','dcat.task=daily-20261209','--network','host','--cpus','16','--memory','256g','--shm-size','8g']
        for dev in ('davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc'):launch+=['--device','/dev/'+dev]
        for mount in [str(root)+':/evidence',str(helper_dir)+':/helpers:ro',str(CANDIDATE)+':/candidate:ro',str(BASE/'b2-screenshot-r2-20261205/release/wheels')+':/base:ro',
            str(native.parent)+':/native:ro',model_path+':/model:ro','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
            '/usr/local/dcmi:/usr/local/dcmi:ro','/usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro','/dev/null:/etc/ld.so.preload:ro']:
            launch+=['-v',mount]
        for mount in hccl_mounts:launch+=['-v',mount]
        if profile=='026':
            for mount in json.loads((BASE/'daily-20261209/overlay-026.json').read_bytes()):launch+=['-v',mount]
        launch+=['--entrypoint','bash',IMAGE,'/evidence/launch.sh']+args;w.save('launch.json',launch)
        save('STARTING');watcher=threading.Thread(target=watch,daemon=True);watcher.start()
        with (root/'server.log').open('w') as log:
            process=subprocess.Popen(launch,stdout=log,stderr=subprocess.STDOUT)
            for _ in range(300):
                assert process.poll() is None,'SERVER_EXITED'
                try:
                    with urllib.request.urlopen('http://127.0.0.1:%s/health'%PORT,timeout=5) as response:
                        if response.status==200:break
                except (OSError,TimeoutError):pass
                save();time.sleep(5)
            else:raise RuntimeError('SERVER_START_TIMEOUT')
            p3_role_profiles.verify_long_prompt(root,w.request)
            save('STEP1_FOUNDATION');bootstrap=control('list');w.save('bootstrap.json',bootstrap)
            from p3_live_checks import actual_members
            identities=m.rpc('group',{});members=actual_members(identities)
            w.save('actual-workers.json',identities)
            assert sorted(r['rank'] for r in bootstrap['ranks'])==sorted(members)
            startup=control('status');w.save('no-dbo-startup.json',startup)
            for row in startup['ranks']:
                policy=row['value']['execution_paths']['tp_startup']
                assert policy and policy['enable_dbo'] is False and policy['context_count']==0,'TP_DBO_STARTUP_UNPROVEN'
            save(output_recovery_policy='PLAN-v1.1: one warmup + three independent clean observations; no NLL interval',
                 output_calibration='performed by installed host before first injection; no extra cold-start requests')
            catalogue=control('list');w.save('catalogue-daily.json',catalogue)
            public=[]
            for internal,definition in REGISTRY['recipes'].items():
                ranks=[dict(rank=r['rank'],supported=r['value']['recipes'][internal]['supported'],
                    reason=r['value']['recipes'][internal].get('reason'),
                    warnings=r['value']['recipes'][internal].get('warnings',[]),
                    targets=r['value']['recipes'][internal].get('targets',[])) for r in catalogue['ranks']]
                public.append(dict(name=definition['public_name'],internal_name=internal,
                    allowed=all(r['supported'] for r in ranks),ranks=ranks))
            summary=dict(rows=public,available_public_names=sorted({r['name'] for r in public if r['allowed']}),
                source_manifest_sha256=SHA,contract_store_enabled=False,qualification_granted=False)
            w.save('daily-catalogue-report.json',summary)
            save('DAILY_CATALOGUE_READY',available_names=len(summary['available_public_names']),step1_seconds=time.monotonic()-start)
            from p3_model_window import cold_start
            save(phase='cold_start_warmup')
            cold_start(model,w.request,m.rpc,root,first)
            if prefix_cache:
                import p3_prefix_probe
                save(phase='prefix_business_before')
                p3_prefix_probe.run(w,m,root,'before')
            import p3_live_checks
            remaining=(list(requested_names) if requested_names else list(names) if group=='variants'
                       else list(dict.fromkeys(v['public_name'] for v in REGISTRY['recipes'].values())))
            save(selected_role_names=remaining,role_only=True)
            if group=='isolated':
                import p3_isolated_trials
                p3_isolated_trials.run(w,m,REGISTRY['recipes'],remaining,save,root,helper_dir/'p3-isolated-plan.json')
            else:
                p3_live_checks.run(w,m,q,REGISTRY['recipes'],remaining,first,save,root,helper_dir/'p3-target-reference.json',per_variant=group in ('variants','kv_batch'),model=model)
            names=()
            durations=[]
            for index,public in enumerate(names):
                # Stop between cases with no active fault. Keep all remaining
                # names explicit for the next bounded window, never drop them.
                allowance=max([600 if with_measure else 360]+[d*1.5 for d in durations])+120
                if 7200-(time.monotonic()-start)<allowance:
                    save('WINDOW_BUDGET_CHECKPOINT',remaining_names=list(names[index:]));break
                case_start=time.monotonic()
                try:run_case(public,records[public])
                except Exception as error:failed_item(public,records[public],error)
                durations.append(time.monotonic()-case_start)
                save(remaining_names=list(names[index+1:]))
            if prefix_cache:
                save(phase='prefix_business_after')
                p3_prefix_probe.run(w,m,root,'after')
            audit=m.rpc('audit');zero(audit);w.save('audit-final.json',audit)
            w.save('readiness.json',w.request('/b3/readiness'))
            role_summary=json.loads((root/'p3-role-trials/summary.json').read_bytes())
            refused=[r['public_name'] for r in role_summary['results'] if r['exit_code']!=0]
            save('WINDOW_BUDGET_CHECKPOINT' if state['remaining_names'] else 'COMPLETED_WITH_ROLE_FAILURES' if refused else 'PASSED' if not state['failed_items'] else 'COMPLETED_WITH_ITEM_FAILURES',
                 phase='R1_CHECKPOINT' if state['remaining_names'] else 'ROLE_CHECKS_COMPLETE',role_failed_names=refused)
    except BaseException as error:
        phase=state.get('phase',state['status'])
        save('FAILED',first_error=type(error).__name__+':'+str(error))
        write(root/'first-error.json',dict(error=repr(error),phase=phase))
        if process is not None:
            command(['docker','top',name,'-eo','pid,ppid,comm,args'],'failed-processes.txt',20)
    finally:
        done.set()
        if watcher is not None:watcher.join(45)
        if process is not None:
            command(['docker','stop','-t','30',name],'stop.txt',60)
            process.wait(timeout=30)
        restoration=[]
        # Weekend reservation: stopped competitors remain stopped. Never delete.
        for cid,item in stopped.items():
            restoration.append(dict(id=cid,name=item['name'],exit_code=0,action='NOT_RESTARTED_PER_WEEKEND_RESERVATION'))
        write(root/'restoration.json',restoration)
        save(ended_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),window_closed=True,isolation_removed=True)
        command(['npu-smi','info'],'npu-after.txt')
        write(root/'SHA256SUMS.json',{str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'})
    return state['status'] in ('PASSED','WINDOW_BUDGET_CHECKPOINT')


if __name__=='__main__':raise SystemExit(not run(sys.argv[1],sys.argv[2],len(sys.argv)>3 and sys.argv[3]=='measure',sys.argv[4].split(',') if len(sys.argv)>4 and sys.argv[4] else None,sys.argv[5] if len(sys.argv)>5 else 'r1',sys.argv[6] if len(sys.argv)>6 else 'daily-r1-20261209',sys.argv[7] if len(sys.argv)>7 else SHA,sys.argv[8] if len(sys.argv)>8 else 'qwen38',len(sys.argv)>9 and sys.argv[9]=='prefix'))
