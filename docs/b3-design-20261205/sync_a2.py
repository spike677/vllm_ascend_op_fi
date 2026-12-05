"""Import compact, SHA-indexed server receipts without inventing qualification."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from update_tasks import update

HERE=Path(__file__).resolve().parent


def sync(window):
    if not window.startswith('w') or not window[1:].isdigit():raise ValueError('WINDOW_NAME')
    code='''import json,pathlib,hashlib,datetime
root=pathlib.Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/windows')/WINDOW
result=dict(window=WINDOW,root=str(root),fetched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),items=[])
for name in ('window-state.json','executor-state.json'):
 if (root/name).exists():result[name]=json.loads((root/name).read_bytes())
paths=list(root.glob('text-representatives-*/b3_*/review.json'))+list(root.glob('text-representatives-*/generic_*/review.json'))
for path in sorted(paths,key=lambda p:(int(p.parent.parent.name.rsplit('-r',1)[-1]),p.parent.name)):
 folder=path.parent
 row=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),review=json.loads(path.read_bytes()),name=folder.name)
 for label in ('inject','clean'):
  p=folder/(label+'.json')
  if p.exists():
   value=json.loads(p.read_bytes());row[label]=dict(wall_seconds=value['seconds'],control_seconds=value['response'].get('elapsed_seconds'))
 for stage in ('baseline','fault','restored'):
  p=folder/stage/'summary.json'
  if p.exists():
   batch=folder/stage/'batch-summary.json'
   if batch.exists():
    rows=json.loads(batch.read_bytes());seconds=sum(r['seconds'] for r in rows)
    known=all(r['completion_tokens'] is not None for r in rows)
    tokens=sum(r['completion_tokens'] or 0 for r in rows)
   else:
    rows=json.loads(p.read_bytes());seconds=sum(r['seconds'] for r in rows)
    known=all(r['tokens_per_second'] is not None for r in rows)
    tokens=sum(round(r['tokens_per_second']*r['seconds']) for r in rows if r['tokens_per_second'] is not None)
   row[stage]=dict(seconds=seconds,tokens_per_second=tokens/seconds if known and seconds else None,
                  returned_tokens=tokens,all_responses_have_token_usage=known)
 result['items'].append(row)
print(json.dumps(result))
'''.replace('WINDOW',repr(window))
    completed=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True,check=True)
    receipt=json.loads(completed.stdout);path=HERE/('a2-'+window+'-progress.json')
    path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    state=json.loads((HERE/'pilot-state.json').read_bytes());remote=receipt['window-state.json']
    state['active_window']=dict(root=receipt['root'],phase=remote['phase'],source_manifest_sha256=remote['source_manifest_sha256'])
    state['card_release_confirmed']=remote.get('isolation_removed',False)
    execution=receipt.get('executor-state.json',{})
    state['active_window']['queue_phase']=execution.get('phase','STARTING')
    state['active_window']['current_item']=execution.get('item')
    state['current_activity']=execution
    for row in receipt['items']:
        task=next((t for t in state['tasks'] if t['name'].replace('.','_')==row['name']),None)
        if task is None:continue
        task.setdefault('candidate_runs',{})[row['path']]=dict(status=row['review']['status'],sha256=row['sha256'])
        task['latest_candidate_review']=dict(status=row['review']['status'],path=row['path'],sha256=row['sha256'],
            source_manifest_sha256=remote['source_manifest_sha256'])
        task['evidence']=list(dict.fromkeys(task['evidence']+[path.name]))
        if row['review']['status']!='PASSED' and task['status']=='代表项实测通过':
            task['status']='已实现'
            task['blocked_reason']='最近候选未通过，保留历史证据，等待审查：'+row['path']
        if row['review']['status']!='PASSED':
            checks=row['review'].get('checks',[])
            task['last_failed_result']=dict(
                restored_requests=sum(c['restored'] for c in checks),total_requests=len(checks),
                answer_changes=sum(c['answer_changed'] and not c['nonfinite'] for c in checks),
                nonfinite_requests=sum(c['nonfinite'] for c in checks),
                rank_counts=row['review'].get('counts',[]),audit=row['review'].get('audit',[]),path=row['path'])
            task['result']=dict(effect=f"未通过：{len(checks)}条请求中有限回答变化{task['last_failed_result']['answer_changes']}条，非有限{task['last_failed_result']['nonfinite_requests']}条；完整恢复{task['last_failed_result']['restored_requests']}条",
                inject_seconds=row.get('inject',{}).get('wall_seconds'),clean_seconds=row.get('clean',{}).get('wall_seconds'),
                measurement_enabled=True,baseline_tokens_per_second=row.get('baseline',{}).get('tokens_per_second'),
                fault_tokens_per_second=row.get('fault',{}).get('tokens_per_second'))
        audit=row['review'].get('audit',[])
        audit_ok=(len(audit)==2 and {a['rank'] for a in audit}=={0,1} and
                  all(a.get('clean') is True and a.get('recovery_required') is False for a in audit))
        if row['review']['status']=='PASSED' and not audit_ok:
            raise ValueError('A2_RECEIPT_AUDIT_INCOMPLETE:'+row['path'])
        if row['review']['status']=='PASSED' and not task.get('evidence_hold'):
            checks=row['review']['checks']
            effect=f"{len(checks)}组4/8-token请求：有限回答变化{sum(c['answer_changed'] and not c['nonfinite'] for c in checks)}组，非有限{sum(c['nonfinite'] for c in checks)}组；完整logits恢复、两rank消费、审计零"
            task.update(status='代表项实测通过',implementation_scope=('c01 候选 CLI；' if window=='w11' else '候选 CFE 前端链；')+'日常模式、未取得验收资格',blocked_reason='',
                result=dict(effect=effect,
                    inject_seconds=row['inject']['wall_seconds'],clean_seconds=row['clean']['wall_seconds'],
                    inject_control_seconds=row['inject']['control_seconds'],clean_control_seconds=row['clean']['control_seconds'],
                    measurement_enabled=True,baseline_tokens_per_second=row['baseline']['tokens_per_second'],fault_tokens_per_second=row['fault']['tokens_per_second']))
    state['stage']='FULL_CANDIDATE_A2_'+execution.get('phase','STARTING')
    (HERE/'pilot-state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf8');update()
    print(json.dumps(dict(window=window,phase=execution.get('phase'),item=execution.get('item'),
                         completed=execution.get('completed',[]),review_count=len(receipt['items'])),ensure_ascii=False))


if __name__=='__main__':sync(sys.argv[1])
