"""Bounded server-side V2 ordinary inference and readonly survey, no inject API."""
import array
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

BASE=Path('/home/dcat-q38-full-20261201/v2-readonly-20261209')
IMAGE='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
MODELS={'qwen38':'/home/models/Eco-Tech/Qwen3.8-27B-w8a8',
        'qwen4':'/home/dcat-q38-full-20261201/qwen4-s0-20261208/model'}
PORT=19594


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def http(path, body=None, timeout=300):
    request=urllib.request.Request('http://127.0.0.1:'+str(PORT)+path,
        data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout) as response:
        data=response.read();return json.loads(data) if data else {}
def rpc(action, payload=None):
    result=http('/collective_rpc',dict(method='v2_readonly',args=[action,payload or {}]))['results']
    assert sorted(x['rank'] for x in result)==[0,1], 'MISSING_RANK'
    return result


def diff_trace(root,a,b):
    rows=[];same=True
    for rank in (0,1):
        left=root/'logits'/a/('rank'+str(rank));right=root/'logits'/b/('rank'+str(rank))
        x=json.loads((left/'manifest.json').read_bytes());y=json.loads((right/'manifest.json').read_bytes())
        assert x['removed'] and y['removed'] and x['events'] and y['events']
        result=dict(rank=rank,left_calls=len(x['events']),right_calls=len(y['events']),calls=[])
        if len(x['events'])!=len(y['events']):same=False
        for i,(u,v) in enumerate(zip(x['events'],y['events'])):
            p=left/u['file'];q=right/v['file'];assert sha(p)==u['sha256'] and sha(q)==v['sha256']
            equal=u['shape']==v['shape'] and u['dtype']==v['dtype'] and u['sha256']==v['sha256']
            item=dict(call=i,shape_left=u['shape'],shape_right=v['shape'],dtype_left=u['dtype'],
                dtype_right=v['dtype'],equal=equal,finite_left=u['finite'],finite_right=v['finite'])
            if not equal:
                same=False
                if u['shape']==v['shape'] and u['dtype']==v['dtype']:
                    code={'torch.bfloat16':'H','torch.float16':'H','torch.float32':'I','torch.float64':'Q'}[u['dtype']]
                    aa=array.array(code);aa.frombytes(p.read_bytes());bb=array.array(code);bb.frombytes(q.read_bytes())
                    count=0;first=[]
                    for j,(av,bv) in enumerate(zip(aa,bb)):
                        if av!=bv:
                            count+=1
                            if len(first)<32:first.append(dict(flat_index=j,left_bits=int(av),right_bits=int(bv)))
                    item.update(different_elements=count,total_elements=len(aa),ratio=count/len(aa),first_positions=first)
            result['calls'].append(item)
        rows.append(result)
    return dict(equal=same,ranks=rows)


def run(kind,number='w01'):
    assert kind in MODELS and number in ('w01','w02','w03','w04','w05')
    root=BASE/(kind+'-'+number);root.mkdir(exist_ok=False)
    name='dcat-v2-readonly-'+kind+'-'+number
    state=dict(status='PRECHECK',kind=kind,container=name,started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_manifest_sha256=sha(BASE/'upload-sha256.json'),read_only=True,product_installed=False,
        max_window_seconds=7200,completed_requests=[],cards=[2,5],isolation_removed=False)
    lock=threading.RLock();stop=threading.Event();start=time.monotonic();closed=False
    stopped_containers={};watch_error=[];watcher=None
    def save(**fields):
        with lock:state.update(fields);write(root/'state.json',state)
    def diagnostics(label):
        for suffix,cmd in [('npu',['npu-smi','info']),('process-tree',['docker','top',name,'-eo','pid,ppid,comm,args'])]:
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=20);(root/(label+'-'+suffix+'.txt')).write_text(r.stdout+r.stderr)
    def isolate(initial=False):
        ids=subprocess.check_output(['docker','ps','-q'],text=True).split()
        if not ids:return
        items=json.loads(subprocess.check_output(['docker','inspect',*ids]))
        for item in items:
            short=item['Name'].lstrip('/').lower()
            devices={x['PathOnHost'] for x in item['HostConfig'].get('Devices',[]) or []}
            cards={x for x in devices if x.startswith('/dev/davinci') and x[len('/dev/davinci'):].isdigit()}
            if not cards or not cards.issubset({'/dev/davinci2','/dev/davinci5'}):continue
            cid=item['Id']
            if not short.startswith(('atk_','atk-','ttk_','ttk-')):
                top=subprocess.run(['docker','top',cid,'-eo','pid,comm,args'],capture_output=True,text=True,timeout=15).stdout
                if '/opt/pt-atk/bin/atk task ' not in top:continue
            stopped_containers.setdefault(cid,dict(name=item['Name'],devices=sorted(cards),initial=initial))
            subprocess.run(['docker','stop','-t','20',cid],check=True,stdout=subprocess.DEVNULL,timeout=40)
            write(root/'isolated-containers.json',stopped_containers)
    def watch():
        while not stop.wait(5):
            try:
                if time.monotonic()-start>7200 or (root/'STOP').exists():raise RuntimeError('WINDOW_LIMIT_OR_OWNER_STOP')
                isolate();save(heartbeat=time.time())
            except BaseException as error:
                watch_error.append(repr(error));save(watch_error=watch_error)
                subprocess.run(['docker','stop','-t','20',name],capture_output=True,timeout=40);return
    def generate(pass_name,index,body):
        label=pass_name+'-%02d'%index;save(current=label)
        request=dict(body);request['request_id']='v2-'+kind+'-'+label
        write(root/(label+'-request.json'),request)
        try:
            write(root/(label+'-start.json'),rpc('logits_start',dict(label=label)))
            begin=time.monotonic();response=http('/v1/completions',request)
            write(root/(label+'-response.json'),response)
            assert response.get('choices'), 'NO_CHOICES'
        finally:
            evidence=rpc('logits_stop');write(root/(label+'-capture.json'),evidence)
        assert all(x['removed'] and x['events'] and not x['errors'] for x in evidence),'LOGITS_CAPTURE_UNPROVEN'
        for row in evidence:
            assert len(row['events'])>=response['usage']['completion_tokens'],'LOGITS_POSITION_CAPTURE_INCOMPLETE'
            assert all(e['rows'] for e in row['events']),'LOGITS_REQUEST_METADATA_MISSING'
            # UNKNOWN row ownership is an explicit survey gap, not a numerical pass.
            # This dedicated API serializes one complete request between start/stop RPCs.
        write(root/(label+'-position-accounting.json'),dict(generated_tokens=response['usage']['completion_tokens'],
            finish_reason=response['choices'][0]['finish_reason'],requested_max_tokens=body['max_tokens'],
            ranks=[dict(rank=x['rank'],computed_positions=len(x['events']),extra_computed_positions=len(x['events'])-response['usage']['completion_tokens']) for x in evidence],
            comparison_scope='all compute_logits calls including in-flight step after EOS'))
        save(completed_requests=state['completed_requests']+[label],last_request_seconds=time.monotonic()-begin)
        return response
    try:
        guard=open('/tmp/dcat-b3-cards-2-5.lock','w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert shutil.disk_usage('/home').free>=10*1024**3
        with socket.socket() as sock:sock.bind(('127.0.0.1',PORT))
        isolate(initial=True);time.sleep(3);npu=subprocess.check_output(['npu-smi','info'],text=True);(root/'npu-before.txt').write_text(npu)
        assert npu.count('No running processes found')==2,'CARDS_NOT_IDLE'
        requests=json.loads((BASE/'requests16.json').read_bytes());assert len(requests['requests'])==16
        write(root/'requests16.json',requests)
        args=['--model','/model','--served-model-name','acceptance','--host','127.0.0.1','--port',str(PORT),
            '--dtype','bfloat16','--quantization','ascend','--tensor-parallel-size','2','--distributed-executor-backend','mp',
            '--enforce-eager','--no-enable-prefix-caching','--language-model-only','--max-model-len','1024',
            '--max-num-seqs','1','--max-num-batched-tokens','8192','--gpu-memory-utilization','0.8','--seed','42',
            '--trust-remote-code','--worker-extension-cls','worker_probe.V2ReadonlyExtension']
        if kind=='qwen4':args+=['--engram-config',json.dumps(dict(cpu_offload=True,disk_offload=False,dp_shared_memory=False))]
        command=['docker','run','--runtime','runc','--name',name,'--label','dcat.task=v2-readonly-20261209','--network','host','--cpus','16','--memory','256g','--shm-size','8g']
        for dev in ['davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc']:command+=['--device','/dev/'+dev]
        for mount in [MODELS[kind]+':/model:ro',str(root)+':/evidence',str(BASE/'probe')+':/probe:ro',str(BASE/'kit-a6')+':/kit:ro',
                      '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','/usr/local/dcmi:/usr/local/dcmi:ro',
                      '/usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro','/dev/null:/etc/ld.so.preload:ro']:command+=['-v',mount]
        shell='set -euo pipefail; unset LD_PRELOAD ASCEND_RT_VISIBLE_DEVICES; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_HOST_IP=127.0.0.1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 GLOO_SOCKET_IFNAME=lo HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_SERVER_DEV_MODE=1 VLLM_USE_V2_MODEL_RUNNER=1; export DCAT_V2_READONLY_AUTHORITY=determinism-and-survey-only DCAT_CONTRACT_SURVEY_AUTHORITY=dedicated-readonly-only DCAT_CONTRACT_SURVEY_MEMBERS="[0,1]"; export PYTHONPATH=/probe:/kit:${PYTHONPATH:-}; export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}; exec python -P /probe/serve_v2.py "$@"'
        command+=['--entrypoint','bash',IMAGE,'-c',shell,'v2-readonly']+args;write(root/'launch.json',command)
        log=(root/'server.log').open('w');process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        watcher=threading.Thread(target=watch,daemon=True);watcher.start();save(status='STARTING')
        for i in range(360):
            assert not watch_error and process.poll() is None,'SERVER_EXITED'
            try:http('/health',timeout=5);break
            except (OSError,ValueError):time.sleep(5)
        else:raise RuntimeError('START_TIMEOUT')
        identity=rpc('identity');write(root/'runner-identity-before.json',identity)
        assert all(x['use_v2_model_runner'] and x['eager'] and not x['prefix_cache'] and x['speculative_config']=='None' for x in identity)
        diagnostics('ready');save(status='DETERMINISM',startup_seconds=time.monotonic()-start)
        outputs={}
        for phase in ('pass1','pass2'):
            outputs[phase]=[generate(phase,i,body) for i,body in enumerate(requests['requests'])]
        comparisons=[]
        for i in range(16):
            result=diff_trace(root,'pass1-%02d'%i,'pass2-%02d'%i)
            result.update(index=i,answers_equal=outputs['pass1'][i]['choices']==outputs['pass2'][i]['choices'])
            comparisons.append(result)
        write(root/'comparison-1-2.json',comparisons)
        if not all(x['equal'] and x['answers_equal'] for x in comparisons):
            save(status='DETERMINISM_THIRD_PASS')
            outputs['pass3']=[generate('pass3',i,body) for i,body in enumerate(requests['requests'])]
            write(root/'comparison-2-3.json',[dict(index=i,answers_equal=outputs['pass2'][i]['choices']==outputs['pass3'][i]['choices'],
                **diff_trace(root,'pass2-%02d'%i,'pass3-%02d'%i)) for i in range(16)])
        save(status='READONLY_SURVEY');write(root/'survey-before.json',http('/v11/contracts'))
        diagnostics('survey')
        capture=False
        try:
            capture=True
            write(root/'capture-start.json',http('/v11/contracts/capture/start',dict(max_events=100000,max_bytes=128*1024*1024)))
            survey_body=dict(requests['requests'][0],request_id='v2-'+kind+'-survey')
            write(root/'survey-request.json',survey_body);write(root/'survey-response.json',http('/v1/completions',survey_body))
        finally:
            if capture:write(root/'capture-stop.json',http('/v11/contracts/capture/stop',{}))
        stopped=json.loads((root/'capture-stop.json').read_bytes())['ranks'];assert sorted(x['rank'] for x in stopped)==[0,1]
        totals={x['rank']:x['total_events'] for x in stopped};write(root/'capture-completeness.json',stopped)
        for cursor in range(0,max(totals.values()),128):
            page=http('/v11/contracts/capture/page',dict(rank_cursors={str(r):min(cursor,n) for r,n in totals.items()},limit=128))
            write(root/('capture-page-%06d.json'%cursor),page)
        generate('post-survey',0,requests['requests'][0]);write(root/'post-survey-comparison.json',diff_trace(root,'pass2-00','post-survey-00'))
        write(root/'survey-after.json',http('/v11/contracts'));write(root/'runner-identity-after.json',rpc('identity'))
        diagnostics('finished')
        save(status='COLLECTED',deterministic=all(x['equal'] and x['answers_equal'] for x in comparisons),
             capture_complete=all(x['complete'] for x in stopped),requests_per_pass=16,passes=len(outputs),qualification_granted=False)
    except BaseException as error:
        save(status='FAILED',first_error=repr(error));(root/'first-error.txt').write_text(traceback.format_exc())
        try:diagnostics('failed')
        except Exception:pass
    finally:
        stop.set()
        if watcher is not None:watcher.join(timeout=60)
        r=subprocess.run(['docker','stop','-t','30',name],capture_output=True,text=True,timeout=60);(root/'stop.txt').write_text(r.stdout+r.stderr)
        inspection=subprocess.run(['docker','inspect',name],capture_output=True,text=True)
        closed=inspection.returncode!=0 or not json.loads(inspection.stdout)[0]['State']['Running']
        restoration=[]
        for cid,item in stopped_containers.items():
            if item['initial']:
                restored=subprocess.run(['docker','start',cid],capture_output=True,text=True,timeout=60)
                restoration.append(dict(id=cid,name=item['name'],exit_code=restored.returncode))
        write(root/'isolation-restoration.json',restoration)
        save(seconds=time.monotonic()-start,window_closed=closed,isolation_removed=True)
        (root/'npu-after.txt').write_text(subprocess.check_output(['npu-smi','info'],text=True))
        write(root/'SHA256SUMS.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'})
    print(json.dumps(state),flush=True)
    return state['status']=='COLLECTED'


if __name__=='__main__':raise SystemExit(not run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'w01'))
