"""Resume the authorized bounded windows; stop on any failure for classification.

Completed chains are never rerun. Each window closes and removes isolation
before the next is launched. This driver does not edit product or grant L3.
"""
import argparse,datetime,hashlib,json,subprocess,sys,time
from pathlib import Path
from prepare_registration import launch_checked
from review_registration import review
from tools.b1_r4.fetch_window import fetch,extract_verified


def run(queue,state,stage4,semantics,environment,output):
    queue,state=Path(queue),Path(state);output=Path(output).resolve()
    load=lambda p:json.loads(Path(p).read_bytes())
    def save(path,value):
        value['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    def remote(root):
        if not root.startswith('/home/dcat-q38-full-20261201/r4-') or '..' in root:raise ValueError('OWNED_WINDOW_REQUIRED')
        code='import json,pathlib\nr=pathlib.Path('+repr(root)+');p=r/"summary.json";p=p if p.exists() else r/"state.json";print(p.read_text() if p.exists() else json.dumps(dict(status="PREPARING",phase="CONTROLLER_SETUP",isolation_removed=False)))'
        p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True,timeout=30)
        if p.returncode:raise ValueError('WINDOW_READ_FAILED:'+p.stderr.decode(errors='replace'))
        return json.loads(p.stdout)
    q=load(queue)
    for index,group in enumerate(q['groups']):
        if group['status']=='FINAL_CHAINS_VERIFIED':continue
        if group['status'] not in ('RUNNING','CLOSED_AWAIT_REVIEW','PREPARED','WAIT_ALL_STAGE4'):raise ValueError('MANUAL_FAILURE_CLASSIFICATION_REQUIRED')
        if group['status'] in ('PREPARED','WAIT_ALL_STAGE4'):
            s=load(state)
            current=s.get('current_npu_window',{})
            if current and current.get('isolation_removed') is not True:raise ValueError('PREVIOUS_ISOLATION_NOT_REMOVED')
            launch=launch_checked(group['package'],stage4)
            group.update(status='RUNNING',root=launch['root'],input_archive_sha256=launch['archive_sha256'])
            save(queue,q);s['current_npu_window']=dict(launch,status='RUNNING',isolation_removed=False);save(state,s)
            print(json.dumps(dict(event='WINDOW_OPENED',index=index,root=launch['root'],mechanisms=group['mechanisms'])),flush=True)
        while True:
            observed=remote(group['root']);s=load(state)
            collected=sum(r['exit_code']==0 for r in (observed.get('demos') or []))
            s['stage5_progress'].update(current_group_collected=collected,current_group_total=len(group['mechanisms']),active_mechanism=observed.get('phase'))
            s['current_npu_window'].update(status=observed['status'],phase=observed.get('phase'),isolation_removed=observed.get('isolation_removed',False));save(state,s)
            if observed.get('isolation_removed') is True:break
            time.sleep(30)
        print(json.dumps(dict(event='WINDOW_CLOSED',index=index,status=observed['status'],isolation_removed=True)),flush=True)
        group.update(status='CLOSED_AWAIT_REVIEW',isolation_removed=True);save(queue,q)
        local=output/('g'+str(index))
        fetch(group['root'],local)
        verified=extract_verified(local)
        group['archive_sha256']=verified['archive_sha256'];group['originals']=verified['replay'];save(queue,q)
        if observed['status']!='PASSED_AWAIT_INDEPENDENT_REVIEW':
            group['status']='FAILED_AWAIT_CLASSIFICATION';save(queue,q)
            raise ValueError('WINDOW_FAILED_REVIEW_ORIGINALS:'+str(local))
        dest=output/('r'+str(index))
        review(verified['replay'],semantics,environment,dest)
        document=load(dest/'review.json')
        if {r['mechanism'] for r in document['items']}!=set(group['mechanisms']):raise ValueError('GROUP_REVIEW_INCOMPLETE')
        document.update(archive_sha256=verified['archive_sha256'],originals_verified=True,isolation_removed=True)
        doc=queue.parent/('b2-registration-queue-'+str(index)+'-review-20261205.json');save(doc,document)
        group.update(status='FINAL_CHAINS_VERIFIED',review=str(doc));save(queue,q)
        s=load(state);s['stage5_progress']['chains_verified']=sum(len(g['mechanisms']) for g in q['groups'] if g['status']=='FINAL_CHAINS_VERIFIED')
        s['stage5_progress']['reviews'].append(dict(path=str(doc),sha256=hashlib.sha256(doc.read_bytes()).hexdigest()))
        s['stage5_progress']['active_mechanism']=None;save(state,s)
        print(json.dumps(dict(event='FINAL_CHAINS_VERIFIED',count=s['stage5_progress']['chains_verified'],total=49)),flush=True)
    q['status']='ALL_FINAL_CHAINS_VERIFIED_L3_PENDING';save(queue,q)
    s=load(state);s['stage5_progress'].update(status='ALL_FINAL_CHAINS_VERIFIED_L3_PENDING',formal_registered=0);save(state,s)
    return dict(status=q['status'],qualification_granted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('queue','state','stage4','semantics','environment','output'):p.add_argument('--'+name,required=True)
    print(json.dumps(run(**vars(p.parse_args()))))
