"""Read-only live P3 status and sealed-original retrieval; no result promotion."""
import argparse,json,hashlib,subprocess,tarfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
from prepare_ca66_v1_no_device import remote,ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('window');p.add_argument('--archive',action='store_true');a=p.parse_args()
    assert a.window.startswith('w') and a.window[1:].isdigit()
    code='from pathlib import Path\nimport json,hashlib,tarfile\np=Path('+repr('/home/dcat-q38-full-20261201/daily-20261209/'+a.window)+')\n'
    code+='''s=json.loads((p/'state.json').read_bytes());result=dict(state=s,items=[])
for name in s.get('completed',[]):
 r=json.loads((p/'items'/name.replace('.','_')/'review.json').read_bytes());e=r.get('effect_validation4',{})
 result['items'].append(dict(name=name,controller_status=r['status'],answer_changed=r['answer_changed'],restored=r['same_instance_bitwise_restored'],audit_zero=r['all_rank_audit_zero'],delta_nll=e.get('delta_nll'),measurement=e.get('status')))
for key,file in [('binding','p3-live-target-comparison.json'),('roles','p3-role-trials/summary.json')]:
 if (p/file).exists():
  result[key]=json.loads((p/file).read_bytes())
result['tail']=(p/'server.log').read_text(errors='replace')[-1200:] if (p/'server.log').exists() else ''
'''
    if a.archive:
        code+='''assert s['window_closed'] and s['isolation_removed'],'WINDOW_STILL_ACTIVE'
hashes=json.loads((p/'SHA256SUMS.json').read_bytes())
for n,h in hashes.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
out=p.with_name(p.name+'-originals.tar.gz')
if not out.exists():
 with tarfile.open(out,'w:gz') as t:t.add(p,arcname=p.name)
result['archive']=dict(path=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),files=len(hashes))
'''
    code+='print(json.dumps(result))';r=json.loads(remote(code))
    local=ROOT/'.codex-tmp/p3-live-20261210'/a.window;local.mkdir(parents=True,exist_ok=True)
    (local/'observed.json').write_text(json.dumps(r,indent=2)+'\n')
    if a.archive:
        target=local/'originals.tar.gz';subprocess.run(['scp','npu-dual:'+r['archive']['path'],str(target)],check=True,capture_output=True)
        assert hashlib.sha256(target.read_bytes()).hexdigest()==r['archive']['sha256']
        with tarfile.open(target) as t:t.extractall(local/'originals',filter='data')
        root=local/'originals'/a.window
        for n,h in json.loads((root/'SHA256SUMS.json').read_bytes()).items():assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    state=ROOT/'docs/v1.1-20261206/entry-audit-20261207/p3-live-state-20261210.json'
    data=json.loads(state.read_bytes()) if state.exists() else dict(windows={},qualification_granted=False)
    data['updated_at']=datetime.now(timezone(timedelta(hours=8))).isoformat()
    previous=data['windows'].get(a.window,{})
    reviewed=local/'independent-review.json'
    review=json.loads(reviewed.read_bytes()) if reviewed.exists() else None
    if review:assert review['source_manifest_sha256']==r['state']['source_manifest_sha256'],'REVIEW_IDENTITY_CHANGED'
    data['windows'][a.window]=dict(state=r['state'],items=r['items'],independent_review_pending=review is None,
        independent_review_sha256=hashlib.sha256(reviewed.read_bytes()).hexdigest() if review else None,
        independent_status=review.get('status',review.get('daily',{}).get('status')) if review else None,
        archive=r.get('archive') or previous.get('archive'))
    state.write_text(json.dumps(data,indent=2)+'\n')
    brief={k:r['state'].get(k) for k in ('status','phase','item','elapsed_seconds','first_error','window_closed','isolation_removed')}
    brief.update(completed=len(r['items']),failed=r['state'].get('failed_items',[]))
    if 'binding' in r:brief['binding']={k:r['binding'][k] for k in ('public_names','exact_target_rows')};brief['binding']['differences']=len(r['binding']['differing_rows'])
    if 'roles' in r:brief['roles']=[{k:x.get(k) for k in ('role','code','exit_code')} for x in r['roles']['results']]
    print(json.dumps(brief));print(r['tail'])

if __name__=='__main__':main()
