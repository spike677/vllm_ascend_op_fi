"""Fixed server-side developer queue; one failure pauses, never repairs itself."""
import datetime
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from queue_policy import Checkpoints,Timing,hang_reason,safe_cleanup,rejected_without_state,ControllerHeartbeat
from queue_policy import target_counts_valid,review_passes,completion_state


def write(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8');tmp.replace(path)


class Executor:
    def __init__(self,root,plan):
        self.root=Path(root).resolve();self.plan=json.loads(Path(plan).read_bytes())
        self.mode=self.plan.get('mode','daily')
        if self.mode not in ('daily','acceptance'):raise ValueError('QUEUE_MODE_REQUIRED')
        state=json.loads((self.root/'window-state.json').read_bytes())
        if state['phase']!='READY':raise ValueError('QUEUE_SERVICE_NOT_READY')
        if state['source_manifest_sha256']!=self.plan['source_manifest_sha256']:raise ValueError('QUEUE_SOURCE_MISMATCH')
        self.container=state['container'];self.url='http://127.0.0.1:'+str(state['port'])
        self.output=self.root/self.plan['output'];self.output.mkdir(exist_ok=True)
        self.ledger=Checkpoints(self.output,self.plan['source_manifest_sha256'],self.plan['members'])
        self.timing=Timing(**self.plan['timing']);self.state=dict(phase='RUNNING',active=False,started_utc=self.now())
        self.controller_heartbeat=ControllerHeartbeat(self.timing.heartbeat_seconds,time.time())
        self.waiting=False;self.control=None;self.started=self.progress=self.heartbeat=time.monotonic()
        self.guard=threading.RLock();self.stop_watch=threading.Event();self.hung=False
        self.last_metrics=0;self.last_tokens=None
        self.lock=(self.root/'test-driver.lock').open('w');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.save()

    @staticmethod
    def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

    def save(self):
        with self.guard:
            self.state['updated_utc']=self.now();write(self.root/'executor-state.json',self.state)

    def post(self,path,body,timeout=300):
        req=urllib.request.Request(self.url+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=timeout) as response:raw=response.read();status=response.status
        except urllib.error.HTTPError as error:raw=error.read();status=error.code
        value=json.loads(raw)
        if status!=200:raise RuntimeError('HTTP_'+str(status)+':'+json.dumps(value)[:1500])
        return value,hashlib.sha256(raw).hexdigest()

    def begin(self,step,control=None):
        if self.hung:raise RuntimeError('QUEUE_WATCHDOG_PAUSED')
        with self.guard:
            self.waiting=True;self.control=control;self.started=self.progress=self.heartbeat=time.monotonic()
            self.state.update(step=step,step_started_utc=self.now());self.save()

    def end(self):
        with self.guard:self.waiting=False;self.control=None;self.progress=self.heartbeat=time.monotonic()
        if self.hung:raise RuntimeError('QUEUE_WATCHDOG_PAUSED')

    def control_call(self,path,label,action,payload=None):
        self.begin(label,action);start=time.monotonic()
        result,sha=self.post('/b3/control',dict(action=action,payload=payload or {}),timeout=180)
        write(path/(label+'.json'),dict(response=result,response_sha256=sha,seconds=time.monotonic()-start))
        self.end()
        if result['exit_code']!=0:raise RuntimeError('CONTROL_REJECTED:'+action+':'+json.dumps(result)[:1500])
        return result

    def cli(self,path,label,verb,name):
        self.begin(label,{'inject':'enable','clean':'clean','query':'status','show':'inspect','list':'list'}[verb])
        start=time.monotonic()
        command=['docker','exec','-e','DCAT_B3_OPERATIONS=/evidence/cli-operations',self.container,
                 'python','-m','dcatpfi_tools.dcat_compat',verb+' '+name,
                 '--cfe','/evidence/b3.cfe','--registry-cli','dcatpfi-b3-registry']
        completed=subprocess.run(command,capture_output=True,text=True,timeout=180)
        (path/(label+'.stdout')).write_text(completed.stdout);(path/(label+'.stderr')).write_text(completed.stderr)
        candidates=[line[len('JSON_FILE='):] for line in completed.stdout.splitlines() if line.startswith('JSON_FILE=')]
        if len(candidates)!=1:raise RuntimeError('CLI_RECEIPT_PATH_MISSING')
        remote=Path(candidates[0]);relative=remote.relative_to('/evidence');receipt=(self.root/relative).resolve()
        receipt.relative_to(self.root)
        result=json.loads(receipt.read_bytes())
        write(path/(label+'.json'),dict(response=result,returncode=completed.returncode,seconds=time.monotonic()-start,
                                      original=str(receipt),sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()))
        self.end()
        if completed.returncode!=result['exit_code'] or completed.returncode!=0:
            if verb=='inject' and completed.returncode==result['exit_code']==4 and result.get('state_unchanged') is True:
                audit=self.control_call(path,label+'-refusal-audit','audit')
                if rejected_without_state(result,audit,self.plan['members']):
                    self.state['active']=False;self.save()
            raise RuntimeError('CLI_REJECTED:'+json.dumps(result)[:1500])
        return result

    def generate(self,path,label,prompt,tokens,temperature):
        self.control_call(path,label+'-observe','measurement',dict(enabled=True))
        rid=self.output.name+'-'+path.parent.name+'-'+path.name+'-'+label
        body=dict(model='acceptance',prompt=prompt,max_tokens=tokens,temperature=temperature,seed=42,
                  return_token_ids=True,request_id=rid)
        write(path/(label+'.request.json'),body)
        self.begin(label);start=time.monotonic()
        result,sha=self.post('/v1/completions',body,timeout=max(5*self.timing.request_seconds,300)+20)
        seconds=time.monotonic()-start
        write(path/(label+'.json'),dict(request=body,response=result,response_sha256=sha,seconds=seconds))
        self.end()
        evidence=self.control_call(path,label+'-evidence','evidence',dict(request_id='cmpl-'+rid))
        hashes=[]
        for rank in evidence['ranks']:
            requests=rank['value']['requests']
            if not requests:raise ValueError('REQUEST_EVIDENCE_EMPTY')
            for steps in requests.values():
                if not steps or any(not s.get('request_row_join') or not s.get('logits_sha256') for s in steps):
                    raise ValueError('FULL_LOGITS_OR_ROW_JOIN_MISSING')
                hashes.append(dict(rank=rank['rank'],steps=[s['logits_sha256'] for s in steps]))
        count=result.get('usage',{}).get('completion_tokens')
        return dict(choices=result.get('choices',[]),nonfinite=result.get('status')=='NONFINITE_RESULT',hashes=hashes,
                    seconds=seconds,tokens_per_second=count/seconds if count else None)

    def format_prompt(self,text):
        return '<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

    def stage(self,path,name,item):
        target=path/name;target.mkdir();results=[]
        questions=self.plan['questions'];prefix=item.get('prefix','')
        for i,q in enumerate(questions):
            prompt=self.format_prompt(prefix+q)
            for count in (4,8):results.append(self.generate(target,str(i)+'-'+str(count),prompt,count,item.get('temperature',0)))
        write(target/'summary.json',results);return results

    def run_item(self,item):
        name=item['name'];path=self.output/name.replace('.','_');path.mkdir()
        self.state.update(item=name,active=False);self.save()
        self.cli(path,'show','show',name)
        if self.mode=='acceptance':
            boot=self.control_call(path,'acceptance-startup','bootstrap')
            if boot.get('mode')!='acceptance':raise ValueError('QUEUE_ACCEPTANCE_STARTUP_REQUIRED')
        warm=path/'uninjected-stability';warm.mkdir()
        prompt=self.format_prompt(item.get('prefix','')+self.plan['questions'][0])
        priming=self.generate(warm,'cold',prompt,4,item.get('temperature',0))
        stable=[self.generate(warm,'repeat'+str(i),prompt,4,item.get('temperature',0)) for i in range(2)]
        write(warm/'review.json',dict(cold=priming,repeats=stable,no_injection=True))
        if any(r['nonfinite'] for r in [priming,*stable]):raise ValueError('WARMUP_NONFINITE')
        if stable[0]['hashes']!=stable[1]['hashes'] or stable[0]['choices']!=stable[1]['choices']:
            raise ValueError('UNINJECTED_BASELINE_UNSTABLE')
        baseline=self.stage(path,'baseline',item)
        if any(r['nonfinite'] for r in baseline):raise ValueError('BASELINE_NONFINITE')
        self.state['active']=None;self.save()
        try:
            enabled=self.cli(path,'inject','inject',name)
            self.state['active']=True;self.save()
            fault=self.stage(path,'fault',item)
            status=self.cli(path,'query','query',name)
        finally:
            if self.state['active'] is True and not self.hung:
                self.cli(path,'clean','clean',name);self.state['active']=False;self.save()
        trace_result=None
        if self.mode=='acceptance':
            from acceptance_extract import extract
            trace_dir=path/'acceptance-trace';trace_dir.mkdir()
            def rpc(action,payload):
                return self.control_call(trace_dir,'page-'+str(len(list(trace_dir.glob('raw-*.json')))),action,payload)
            trace_result=extract(enabled,members=self.plan['members'],rpc=rpc,
                save=lambda index,payload,response:write(trace_dir/('raw-'+str(index)+'.json'),dict(payload=payload,response=response)))
            write(trace_dir/'review.json',{k:v for k,v in trace_result.items() if k!='pages'})
        restored=self.stage(path,'restored',item)
        audit=self.control_call(path,'audit','audit')
        checks=[dict(restored=a['choices']==b['choices'] and a['hashes']==b['hashes'],
                     answer_changed=(f.get('answer_available',not f['nonfinite']) and
                        [c.get('text') for c in a['choices']]!=[c.get('text') for c in f['choices']]),
                     nonfinite=f['nonfinite']) for a,f,b in zip(baseline,fault,restored)]
        count_checks=[]
        for rank in status['ranks']:
            row=rank['value'];targets=row['targets']
            count_checks.append(dict(rank=rank['rank'],passed=rank.get('ok') is True and target_counts_valid(row),
                                     applied=sum(t['applied'] for t in targets)))
        audits=[]
        for rank in audit['ranks']:
            row=rank['value'];clean=row['owner'] is None and all(row[k]==0 for k in
                ('active_hooks','method_pins','snapshots','pending','kv_leases','native_regions'))
            audits.append(dict(rank=rank['rank'],clean=clean,recovery_required=row['recovery_required']))
        passed=review_passes(checks,count_checks,audits,self.plan['members'])
        review=dict(status='PASSED' if passed else 'FAILED',checks=checks,counts=count_checks,audit=audits,
                    qualification_granted=False,mode=self.mode,source_manifest_sha256=self.plan['source_manifest_sha256'],
                    acceptance_trace_review=trace_result['review'] if trace_result else None)
        write(path/'review.json',review)
        if not passed:raise RuntimeError('ITEM_REVIEW_FAILED:'+name)
        self.ledger.complete(name,[p for p in path.rglob('*') if p.is_file()],audits)
        self.state.setdefault('completed',[]).append(name);self.save()

    def collect(self):
        folder=self.output/'diagnostics';folder.mkdir(exist_ok=True);result={}
        commands={'npu':['npu-smi','info'], 'logs':['docker','logs','--tail','160',self.container],
                  'processes':['docker','top',self.container,'-eo','pid,ppid,args'],
                  'inspect':['docker','inspect',self.container]}
        for name,cmd in commands.items():
            try:
                value=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
                (folder/(name+'.txt')).write_text(value.stdout+'\n'+value.stderr);result[name]=value.returncode
                if name=='processes':
                    for line in value.stdout.splitlines()[1:]:
                        fields=line.split(maxsplit=2)
                        if len(fields)==3 and ('python' in fields[2] or 'VLLM::' in fields[2]):
                            try:
                                stack=subprocess.run(['py-spy','dump','-p',fields[0]],capture_output=True,text=True,timeout=10)
                                (folder/('stack-'+fields[0]+'.txt')).write_text(stack.stdout+'\n'+stack.stderr)
                            except Exception as error:(folder/('stack-'+fields[0]+'.txt')).write_text(repr(error))
            except Exception as error:result[name]=repr(error)
        try:
            with urllib.request.urlopen(self.url+'/metrics',timeout=5) as response:(folder/'metrics.txt').write_bytes(response.read())
        except Exception as error:result['metrics']=repr(error)
        return result

    def stop_container(self):
        row=json.loads(subprocess.check_output(['docker','inspect',self.container]))[0]
        cards={d['PathOnHost'] for d in row['HostConfig']['Devices'] if d['PathOnHost'].startswith('/dev/davinci') and d['PathOnHost']!='/dev/davinci_manager'}
        if row['Config']['Labels'].get('dcat.task')!='b3-pilot' or cards!={'/dev/davinci2','/dev/davinci5'}:
            raise ValueError('QUEUE_STOP_OWNERSHIP_UNPROVEN')
        result=subprocess.run(['docker','stop','--time','20',row['Id']],capture_output=True,text=True,timeout=30)
        return dict(returncode=result.returncode,container=row['Name'])

    def cleanup(self):
        def clean():
            result,_=self.post('/b3/control',dict(action='clean'),timeout=30)
            rows=result.get('ranks',[])
            result['all_ranks_restored']=(sorted(r['rank'] for r in rows)==sorted(self.plan['members']) and
                all(r.get('ok') and r['value'].get('restored') and not r['value']['audit']['recovery_required'] for r in rows))
            return result
        result=safe_cleanup(active=self.state['active'],collect=self.collect,clean=clean,stop=self.stop_container,
                            write=lambda result:write(self.output/'failure-cleanup.json',result))
        if result['recovery']=='PROVEN':
            with self.guard:self.state['active']=False;self.save()
        return result

    def watchdog(self):
        while not self.stop_watch.wait(1):
            with self.guard:
                now=time.monotonic();self.heartbeat=now
                reason=hang_reason(self.timing,now=now,waiting=self.waiting,last_progress=self.progress,
                    heartbeat=self.heartbeat,control=self.control,control_started=self.started if self.control else None)
            if now-self.last_metrics>5:
                self.last_metrics=now
                try:
                    with urllib.request.urlopen(self.url+'/metrics',timeout=2) as response:raw=response.read().decode()
                    def metric(name):
                        values=re.findall(r'^vllm:'+name+r'(?:\{[^\n]*\})? ([0-9.eE+-]+)$',raw,re.M)
                        return sum(map(float,values)) if values else None
                    tokens=metric('generation_tokens_total')
                    if tokens is not None and self.last_tokens is not None and tokens>self.last_tokens:
                        with self.guard:self.progress=time.monotonic()
                    self.last_tokens=tokens
                    pending=metric('num_requests_waiting');running=metric('num_requests_running');usage=metric('kv_cache_usage_perc')
                    if self.waiting and pending is not None and pending>0 and running==0 and usage==0:
                        reason='CAPACITY_WITHOUT_WORK'
                except Exception:pass
            # Controller heartbeat is external to the queue thread.
            try:
                raw=(self.root/'window-state.json').read_bytes()
            except OSError:raw=None
            heartbeat_reason=self.controller_heartbeat.observe(raw,time.time())
            if heartbeat_reason:reason=heartbeat_reason
            if reason:
                self.hung=True;self.state.update(phase='HUNG',reason=reason);self.save();self.cleanup();return

    def run(self):
        thread=threading.Thread(target=self.watchdog,daemon=False);thread.start()
        try:
            self.ledger.verify_completed()
            for item in self.plan['items']:
                if (self.root/'STOP_AFTER_ITEM').exists():break
                if self.ledger.state['items'].get(item['name'],{}).get('status')=='COMPLETE':continue
                if item['name'] in self.ledger.state['items']:raise ValueError('INCOMPLETE_ITEM_REQUIRES_CODEX_REVIEW')
                self.run_item(item)
            self.state.update(completion_state(self.plan['items'],self.ledger.state['items']));self.save()
        except BaseException:
            self.state.update(phase='PAUSED',failure=traceback.format_exc());self.save()
            self.ledger.record_failure(self.state.get('item','startup'),self.state['failure'])
            if not self.hung:self.cleanup()
            raise
        finally:
            # Cleanup callbacks have bounded IO. Never terminate their thread
            # while standard restore or an owned-container stop is in progress.
            self.stop_watch.set();thread.join()


if __name__=='__main__':Executor(sys.argv[1],sys.argv[2]).run()
