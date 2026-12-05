"""Fetch closed originals and invoke the unchanged final-chain gate; no execution."""
import argparse,hashlib,json,subprocess,datetime
from pathlib import Path
from tools.b1_r4.fetch_window import download_existing
from tools.b2_business.review_registration import review

def run(snapshot,queue,semantics,environment,output):
 snapshot,queue,output=map(Path,(snapshot,queue,output));state=json.loads(snapshot.read_bytes())['queue'];q=json.loads(queue.read_bytes());root=queue.parent
 for i,group in enumerate(q['groups']):
  if group['status']=='FINAL_CHAINS_VERIFIED':continue
  server=state['windows'].get('worker-group-'+str(i),{})
  if server.get('status')!='COLLECTED_SHA_AND_AUDIT_VERIFIED':continue
  if server['tool_archive_sha256']!=group['input_archive_sha256']:raise ValueError('SERVER_FIXED_TOOL_CHANGED')
  dest=output/str(i);dest.mkdir(parents=True,exist_ok=True);local=dest/'originals';local.mkdir(exist_ok=True)
  try:
   fetched=download_existing(server['root'],local)
   if fetched['archive_sha256']!=server['archive_sha256']:raise ValueError('SERVER_ARCHIVE_CHANGED')
   result=review(fetched['replay'],semantics,environment,dest/'review')
   doc=dest/'review/review.json';body=json.loads(doc.read_bytes())
   if body['implementation_sha256']!=q['implementation_sha256'] or set(body['checked_mechanisms'])!=set(group['mechanisms']):raise ValueError('GROUP_REVIEW_SCOPE_CHANGED')
   # Preserve the entire original manifest. No summary deletion or status-only pass.
   delivered=root/('b2-worker-group-'+str(i)+'-review-20261205.json');delivered.write_bytes(doc.read_bytes())
   group.update(status='FINAL_CHAINS_VERIFIED',root=server['root'],archive_sha256=fetched['archive_sha256'],isolation_removed=True,review=str(delivered),review_sha256=hashlib.sha256(delivered.read_bytes()).hexdigest())
   queue.write_text(json.dumps(q,indent=2)+'\n')
   path=root/'overnight-state-20261204.json';current=json.loads(path.read_bytes());current['stage5_progress']['chains_verified']=sum(len(x['mechanisms']) for x in q['groups'] if x['status']=='FINAL_CHAINS_VERIFIED')
   current['stage5_progress']['reviews'].append(dict(path=str(delivered),sha256=group['review_sha256']))
   current['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();path.write_text(json.dumps(current,indent=2)+'\n')
   print(json.dumps(dict(group=i,status=result['status'],verified=current['stage5_progress']['chains_verified'])),flush=True)
  except BaseException:
   code="from pathlib import Path;Path('/home/dcat-q38-full-20261201/b2-server-queue-20261205/PAUSE').write_text('Independent review failed; wait at window boundary')"
   p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
   if p.returncode:print('PAUSE_WRITE_FAILED:'+p.stderr.decode(errors='replace'),flush=True)
   raise
 if all(x['status']=='FINAL_CHAINS_VERIFIED' for x in q['groups']):
  q['status']='ALL_FINAL_CHAINS_VERIFIED_L3_PENDING';queue.write_text(json.dumps(q,indent=2)+'\n')
 return dict(verified=sum(len(x['mechanisms']) for x in q['groups'] if x['status']=='FINAL_CHAINS_VERIFIED'),total=49,qualification_granted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for n in ('snapshot','queue','semantics','environment','output'):p.add_argument('--'+n,required=True)
 print(json.dumps(run(**vars(p.parse_args()))))
