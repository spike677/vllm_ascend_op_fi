"""One candidate, independent per-item checkpoints, no automatic repairs."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


def write(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def audit_clean(audit):
    rows=audit.get('ranks',[])
    return (audit.get('exit_code')==0 and len(rows)==2 and {r.get('rank') for r in rows}=={0,1}
            and all(r.get('ok') and r['value']['owner'] is None and not r['value']['recovery_required']
                    and all(r['value'][k]==0 for k in ('active_hooks','method_pins','snapshots','pending','kv_leases',
                                                       'native_regions','hccl_state','hccl_buffer_bytes')) for r in rows))


def require_transport(actual, expected):
    if actual.strip()!=expected:
        raise ValueError('CFE_CONTROL_URL_MISMATCH:'+actual.strip()+' expected '+expected)


def main(root):
    root=Path(root); config=json.loads((root/'campaign-plan.json').read_bytes())
    state=dict(status='WAITING_FOR_SERVICE',candidate='c22',items=[],started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    def save():
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();write(root/'campaign-state.json',state)
    def audit(label):
        request=urllib.request.Request(url+'/b3/control',data=b'{"action":"audit"}',headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=30) as reply: raw=reply.read()
        value=json.loads(raw);write(root/(label+'-audit.json'),dict(response=value,sha256=hashlib.sha256(raw).hexdigest()))
        if not audit_clean(value):raise RuntimeError('RANK_AUDIT_NOT_ZERO:'+label)
    save()
    while True:
        if (root/'window-state.json').exists():
            ws=json.loads((root/'window-state.json').read_bytes())
            if ws['phase']=='READY':break
            if ws['phase']=='WINDOW_CLOSED':
                state.update(status='STARTUP_FAILED',reason=ws.get('error'));save();return
        time.sleep(3)
    url='http://127.0.0.1:'+str(ws['port']);state['status']='RUNNING';save()
    try:
        actual=subprocess.check_output(['docker','exec',ws['container'],'python','-c',
            'import os;print(os.environ.get("DCAT_B3_URL","http://127.0.0.1:18949"))'],text=True)
        require_transport(actual,url)
        write(root/'cfe-transport-preflight.json',dict(status='PASSED',configured=actual.strip(),expected=url))
        audit('campaign-start')
        boot=json.loads((root/'bootstrap.json').read_bytes())
        for index,entry in enumerate(config['items']):
            if time.time()>=ws['stop_new_work_epoch'] or (root/'STOP_AFTER_ITEM').exists():break
            row=dict(public_name=entry['public_name'],internal_name=entry['name'],profile=entry['profile'],status='RUNNING',phases={})
            state['items'].append(row);state['current_item']=entry['public_name'];save()
            available=[dict(rank=r['rank'],recipe=r['value']['recipes'].get(entry['name'])) for r in boot['ranks']]
            if len(available)!=2 or any(not r['recipe'] or not r['recipe']['supported'] for r in available):
                row.update(status='FAILED',reason='CAPABILITY_UNSUPPORTED',capability=available);save();continue
            questions=config['vision_questions'] if entry['profile']=='vision' else config['questions']
            for phase in ('full','daily'):
                label=f'{index:02d}-{phase}'; plan=dict(config)
                plan.update(items=[{k:v for k,v in entry.items() if k in ('name','prefix','temperature')}],
                            profile=entry['profile'],phase=phase,output=label,questions=questions)
                if phase=='daily':
                    full_path=root/f'{index:02d}-full'/entry['name'].replace('.','_')/'review.json'
                    prior=json.loads(full_path.read_bytes())
                    if prior['status']!='PASSED':raise ValueError('DAILY_REQUIRES_FULL_PASS')
                    plan['prior_full_review']=dict(path=str(full_path),sha256=hashlib.sha256(full_path.read_bytes()).hexdigest())
                    # Preserve all 8 questions for B8. Other daily checks use one
                    # witnessed question, keeping 4 then 8 token ordering.
                    if entry['profile']!='b8':
                        checks=prior['checks'];chosen=next((i for i in range(1,len(checks),2) if checks[i]['answer_changed'] or checks[i]['nonfinite']),None)
                        if chosen is None: chosen=next(i for i,c in enumerate(checks) if c['answer_changed'] or c['nonfinite'])
                        plan['questions']=[questions[chosen//2]]
                plan_path=root/(label+'-plan.json');write(plan_path,plan)
                started=time.time();row['current_phase']=phase;save()
                with (root/(label+'.log')).open('w') as log:
                    p=subprocess.run([sys.executable,'-S',str(root/'profile-tools/profile_executor.py'),str(root),str(plan_path)],stdout=log,stderr=subprocess.STDOUT)
                es=json.loads((root/'executor-state.json').read_bytes());write(root/(label+'-executor-state.json'),es)
                review_path=root/label/entry['name'].replace('.','_')/'review.json'
                reviewed=json.loads(review_path.read_bytes()) if review_path.exists() else None
                passed=p.returncode==0 and es['phase']=='COMPLETED' and reviewed and reviewed['status']=='PASSED'
                row['phases'][phase]=dict(status='PASSED' if passed else 'FAILED',seconds=time.time()-started,
                    output=str(root/label),review=str(review_path) if reviewed else None,returncode=p.returncode,
                    reason=es.get('failure'))
                audit(label);save()
                if not passed:row.update(status='FAILED',reason=es.get('failure'));break
            else:row['status']='PASSED'
            row.pop('current_phase',None);save()
        state.update(status='COMPLETED' if len(state['items'])==len(config['items']) else 'WINDOW_BOUNDARY',current_item=None)
        audit('campaign-final');state['final_audit_zero']=True;save()
    except BaseException as error:
        import traceback
        state.update(status='PAUSED',failure=traceback.format_exc());save()
    finally:
        # No automatic repair or candidate mutation. Stop only this owned window.
        (root/'STOP').write_text('campaign reached safe boundary or stopped after unproven recovery\n')


if __name__=='__main__':main(sys.argv[1])
