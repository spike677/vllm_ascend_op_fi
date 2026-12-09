"""Bounded N1 ordinary-service window. Only task-owned service and authorized ATK."""
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

BASE=Path('/home/dcat-q38-full-20261201/n1-readonly-20261209')
V2=Path('/home/dcat-q38-full-20261201/v2-readonly-20261209')
PORT=19595


def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,x):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def http(path,body=None,timeout=300):
    req=urllib.request.Request('http://127.0.0.1:'+str(PORT)+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r:
        x=r.read();return json.loads(x) if x else {}
def rpc(action,payload=None):
    rows=http('/collective_rpc',dict(method='v2_readonly',args=[action,payload or {}]))['results']
    assert sorted(x['rank'] for x in rows)==[0,1],'MISSING_RANK';return rows


def boundary_diff(root,a,b):
    out=[]
    for rank in (0,1):
        ds=[root/'boundaries'/label/('rank'+str(rank)) for label in (a,b)]
        traces=[json.loads((d/'manifest.json').read_bytes()) for d in ds]
        assert all(x['removed'] and not x['errors'] and not x['truncated'] for x in traces),'BOUNDARY_CAPTURE_INCOMPLETE'
        rows=[]
        for u,v in zip(traces[0]['events'],traces[1]['events']):
            if (u['kind'],u['name'])!=(v['kind'],v['name']):
                rows.append(dict(sequence=u['sequence'],kind='STRUCTURE_DIFFERENCE',left=[u['kind'],u['name']],right=[v['kind'],v['name']]));break
            if len(u['tensors'])!=len(v['tensors']):rows.append(dict(sequence=u['sequence'],kind='TENSOR_TREE_DIFFERENCE',name=u['name']));continue
            changed=[dict(path=x['path'],left_sha=x.get('sha256'),right_sha=y.get('sha256'),left_shape=x['shape'],right_shape=y['shape']) for x,y in zip(u['tensors'],v['tensors']) if x.get('sha256')!=y.get('sha256') or x['shape']!=y['shape'] or x['dtype']!=y['dtype']]
            if changed:rows.append(dict(sequence=u['sequence'],kind=u['kind'],name=u['name'],changed=changed))
        out.append(dict(rank=rank,event_counts=[len(t['events']) for t in traces],differences=rows,first=rows[0] if rows else None))
    return out


def run(window='w01'):
    assert window in ('w01','w02','w03')
    root=BASE/window;root.mkdir(exist_ok=False);name='dcat-n1-readonly-'+window
    state=dict(status='PRECHECK',started_at=stamp(),window=window,container=name,read_only=True,max_window_seconds=7200,completed=[],isolation_removed=False)
    mutex=threading.RLock();stop=threading.Event();initial={};isolated={};errors=[];start=time.monotonic();watcher=None;created=False
    def save(**x):
        with mutex:state.update(x);write(root/'state.json',state)
    def diagnostics(label):
        for suffix,cmd in [('npu',['npu-smi','info']),('processes',['docker','top',name,'-eo','pid,ppid,comm,args'])]:
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=20);(root/(label+'-'+suffix+'.txt')).write_text(r.stdout+r.stderr)
    def isolate(first=False):
        ids=subprocess.check_output(['docker','ps','-q'],text=True).split()
        if not ids:return
        for x in json.loads(subprocess.check_output(['docker','inspect',*ids])):
            devices=[d['PathOnHost'] for d in x['HostConfig'].get('Devices') or []]
            cards={d for d in devices if d.startswith('/dev/davinci') and d[len('/dev/davinci'):].isdigit()}
            if not cards or not cards.issubset({'/dev/davinci2','/dev/davinci5'}):continue
            if x['Name'].lstrip('/').startswith('dcat-'):continue
            top=subprocess.run(['docker','top',x['Id'],'-eo','pid,comm,args'],capture_output=True,text=True,timeout=15).stdout
            if not x['Name'].lstrip('/').lower().startswith(('atk_','atk-')) and '/opt/pt-atk/bin/atk task ' not in top:continue
            record=dict(id=x['Id'],name=x['Name'],devices=devices,auto_remove=x['HostConfig'].get('AutoRemove'),restart_policy=x['HostConfig'].get('RestartPolicy'),started_at=x['State']['StartedAt'],stop_requested_at=stamp(),initial=first)
            isolated[x['Id']]=record
            if first:initial[x['Id']]=record
            write(root/'isolated-containers.json',isolated)
            r=subprocess.run(['docker','stop','-t','20',x['Id']],capture_output=True,text=True,timeout=40)
            record.update(stop_returned_at=stamp(),exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr);write(root/'isolated-containers.json',isolated)
            if r.returncode:raise RuntimeError('ATK_STOP_FAILED')
    def watch():
        while not stop.wait(5):
            try:
                if time.monotonic()-start>7200 or (root/'STOP').exists():raise RuntimeError('WINDOW_LIMIT_OR_STOP')
                isolate();save(heartbeat=stamp())
            except BaseException as error:
                errors.append(repr(error));save(watch_errors=errors)
                if created:subprocess.run(['docker','stop','-t','30',name],capture_output=True,timeout=60)
                return
    def generate(label,body,mode='logits',focus=None):
        save(current=label)
        body=dict(body,request_id='n1-'+window+'-'+label);write(root/(label+'-request.json'),body)
        action='n1' if mode=='boundaries' else 'logits'
        begin=time.monotonic();rpc(action+'_start',dict(label=label,focus=focus))
        qsa=window in ('w02','w03')
        if qsa:write(root/(label+'-qsa-start.json'),rpc('n1_qsa_start',dict(label=label)))
        try:
            response=http('/v1/completions',body);write(root/(label+'-response.json'),response)
        finally:
            receipt=rpc(action+'_stop');write(root/(label+'-stop.json'),receipt)
            if qsa:
                qr=rpc('n1_qsa_stop');write(root/(label+'-qsa-stop.json'),qr)
                assert all(r['removed'] and not r['errors'] and not r['truncated'] and r['events']>0 for r in qr),'QSA_CAPTURE_FAILED'
        assert all(x['removed'] and not x.get('errors') and not x.get('truncated') for x in receipt),'CAPTURE_FAILED'
        save(completed=state['completed']+[label],last_seconds=time.monotonic()-begin)
        return response
    try:
        guard=open('/tmp/dcat-b3-cards-2-5.lock','w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert shutil.disk_usage('/home').free>=10*1024**3,'DISK_LOW'
        with socket.socket() as sock:sock.bind(('127.0.0.1',PORT))
        assert subprocess.run(['docker','inspect',name],capture_output=True).returncode!=0,'CONTAINER_NAME_EXISTS'
        isolate(True);time.sleep(2);npu=subprocess.check_output(['npu-smi','info'],text=True);(root/'before-npu.txt').write_text(npu)
        assert npu.count('No running processes found')==2,'CARDS_NOT_IDLE'
        command=json.loads((V2/'qwen4-w01/launch.json').read_bytes())
        for i,v in enumerate(command):
            if v=='dcat-v2-readonly-qwen4-w01':command[i]=name
            elif v=='dcat.task=v2-readonly-20261209':command[i]='dcat.task=n1-readonly-20261209'
            elif v==str(V2/'qwen4-w01')+':/evidence':command[i]=str(root)+':/evidence'
            elif v==str(V2/'probe')+':/probe:ro':command[i]=str(Path(__file__).resolve().parent)+':/probe:ro'
            elif v=='19594':command[i]=str(PORT)
            elif v=='worker_probe.V2ReadonlyExtension':command[i]='n1_probe.N1Extension'
            elif '/probe/serve_v2.py' in v:command[i]=v.replace('/probe/serve_v2.py','/probe/serve_n1.py')
        if window in ('w02','w03'):
            command[command.index('--max-model-len')+1]='8192'
            command[command.index('--max-num-seqs')+1]='8'
        if window=='w03':
            # This changes one upstream switch; its internal NZ/collective
            # consequences are recorded, not independently adjusted here.
            command[2:2]=['-e','VLLM_BATCH_INVARIANT=1','-e','DCAT_N1_DETERMINISM_TRACE=1']
        write(root/'launch.json',command)
        log=(root/'server.log').open('w');process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT);created=True
        watcher=threading.Thread(target=watch,daemon=True);watcher.start();save(status='STARTING')
        for _ in range(360):
            assert process.poll() is None and not errors,'SERVER_EXITED'
            try:http('/health',timeout=5);break
            except (OSError,ValueError):time.sleep(5)
        else:raise RuntimeError('START_TIMEOUT')
        write(root/'identity.json',rpc('identity'));write(root/'indexer-facts.json',rpc('n1_identity'));diagnostics('ready')
        if window=='w03':
            switch=rpc('n1_determinism');write(root/'determinism-effective.json',switch)
            assert all(r['effective'] for r in switch),'DETERMINISM_SWITCH_NOT_PROVEN_EFFECTIVE'
        source=json.loads((V2/'requests16.json').read_bytes())['requests'][0]
        tokens=http('/tokenize',dict(model='acceptance',prompt=source['prompt']))['tokens'];write(root/'fixed-token-history.json',tokens)
        body=dict(source,prompt=tokens,max_tokens=1)
        save(status='CAPTURING',startup_seconds=time.monotonic()-start)
        if window=='w01':
            for label in ('layers-a','layers-b'):generate(label,body,'boundaries')
            diff=boundary_diff(root,'layers-a','layers-b');write(root/'layer-diff.json',diff)
            first=next((r for r in diff[0]['differences'] if r['kind'] in ('module_output','method_output')),None)
            if first:
                focus=first['name'];write(root/'operator-focus.json',dict(focus=focus,reason='first changed output boundary in rank0'))
                for label in ('operators-a','operators-b'):generate(label,body,'boundaries',focus)
                write(root/'operator-diff.json',boundary_diff(root,'operators-a','operators-b'))
            for i in range(8):generate('baseline-%02d'%i,body)
        elif window=='w02':
            facts=json.loads((root/'indexer-facts.json').read_bytes());budgets={v['token_topk'] for r in facts for v in r['indexers'] if v['token_topk']}
            assert len(budgets)==1,'QSA_BUDGET_AMBIGUOUS';budget=budgets.pop();assert budget+64<8192,'QSA_BUDGET_OUTSIDE_WINDOW'
            for label,length in [('below',max(1,budget-32)),('above',budget+32)]:
                prompt=(tokens*((length+len(tokens)-1)//len(tokens)))[:length]
                long_body=dict(body,prompt=prompt)
                for i in range(2):generate(label+'-%02d'%i,long_body)
            for i in range(2):generate('serial-%02d'%i,body)
            # No request-boundary capture RPC during concurrency: capture entire pair, retain actual prepared row metadata.
            rpc('logits_start',dict(label='parallel'))
            write(root/'parallel-qsa-start.json',rpc('n1_qsa_start',dict(label='parallel')))
            try:
                with concurrent.futures.ThreadPoolExecutor(2) as pool:
                    responses=list(pool.map(lambda i:http('/v1/completions',dict(body,request_id='n1-parallel-'+str(i))),range(2)))
                write(root/'parallel-responses.json',responses)
            finally:
                receipt=rpc('logits_stop');write(root/'parallel-stop.json',receipt)
                qr=rpc('n1_qsa_stop');write(root/'parallel-qsa-stop.json',qr)
                assert all(r['removed'] and not r['errors'] for r in receipt),'PARALLEL_LOGITS_CAPTURE_FAILED'
                assert all(r['removed'] and not r['errors'] and not r['truncated'] and r['events']>0 for r in qr),'PARALLEL_QSA_CAPTURE_FAILED'
        else:
            # Owner-approved w03 addition: compare the same first MoE return
            # boundary, independently of the final logits distribution.
            focus_record=json.loads((BASE/'w01/operator-focus.json').read_bytes())
            focus=focus_record['focus']
            assert '.layers.0.mlp' in focus,'FIRST_MOE_FOCUS_UNPROVEN'
            write(root/'operator-focus.json',dict(focus=focus,source_sha256=sha(BASE/'w01/operator-focus.json')))
            for label in ('operators-a','operators-b'):generate(label,body,'boundaries',focus)
            write(root/'operator-diff.json',boundary_diff(root,'operators-a','operators-b'))
            for i in range(8):generate('baseline-%02d'%i,body)
            # The readonly ASGI gate serializes HTTP requests. Submit both
            # prompts inside ONE completion request; still verify actual rows.
            for i in range(2):
                response=generate('batched-%02d'%i,dict(body,prompt=[tokens,tokens]))
                assert sorted(c['index'] for c in response['choices'])==[0,1],'BATCH_CHOICE_INDEX_MISMATCH'
            write(root/'determinism-after.json',rpc('n1_determinism'))
        diagnostics('finished');save(status='COLLECTED',qualification_granted=False)
    except BaseException as error:
        save(status='FAILED',first_error=repr(error));(root/'first-error.txt').write_text(traceback.format_exc())
        try:diagnostics('failed')
        except Exception:pass
    finally:
        stop.set()
        if watcher:watcher.join(60)
        if created:
            r=subprocess.run(['docker','stop','-t','30',name],capture_output=True,text=True,timeout=60);(root/'stop.txt').write_text(r.stdout+r.stderr)
        closed=subprocess.run(['docker','inspect','--format','{{.State.Running}}',name],capture_output=True,text=True)
        restored=[]
        for cid,item in initial.items():
            r=subprocess.run(['docker','start',cid],capture_output=True,text=True,timeout=60)
            check=subprocess.run(['docker','inspect','--format','{{.State.Status}}',cid],capture_output=True,text=True)
            restored.append(dict(id=cid,name=item['name'],at=stamp(),exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,inspect_stdout=check.stdout,inspect_stderr=check.stderr))
        write(root/'restoration.json',restored)
        save(ended_at=stamp(),seconds=time.monotonic()-start,window_closed=closed.returncode!=0 or closed.stdout.strip()=='false',isolation_removed=True)
        write(root/'SHA256SUMS.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'})
    print(json.dumps(state),flush=True);return state['status']=='COLLECTED'


if __name__=='__main__':raise SystemExit(not run(sys.argv[1] if len(sys.argv)>1 else 'w01'))
