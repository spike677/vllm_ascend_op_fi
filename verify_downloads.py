"""Verify both archives, source mapping, web bytes and inference controls."""
import argparse,hashlib,json,pathlib,zipfile
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--extract-to');a=ap.parse_args();R=pathlib.Path(__file__).resolve().parent
 m=json.loads((R/'manifest.json').read_bytes());mapping=json.loads((R/'source_mapping.json').read_bytes());members={};total=0
 assert sha((R/'source_mapping.json').read_bytes())==m['source_mapping_sha256']
 for row in m['archives']:
  p=R/row['path'];assert sha(p.read_bytes())==row['sha256'];assert p.stat().st_size==row['bytes']
  with zipfile.ZipFile(p) as z:
   assert z.testzip() is None
   inventory=json.loads(z.read('MANIFEST-'+row['group']+'.json'))
   assert len(z.namelist())==len(inventory)+1 and len(set(z.namelist()))==len(z.namelist())
   for name,item in inventory.items():
    b=z.read(name);assert len(b)==item['bytes'] and sha(b)==item['sha256'];assert name not in members
    members[name]=b;total+=len(b)
    web=name.removeprefix('data/cases/') if name.startswith('data/cases/') else name.removeprefix('data/common/')
    assert (R/web).read_bytes()==b,web
 for row in mapping['files']:
  b=members[row['archive_member']];assert sha(b)==row['sha256'] and len(b)==row['bytes']
 assert len([n for n in members if n.endswith('/dump.json')])==32
 for group,start in [('baseline',8),('fault',16)]:
  for step in range(start,start+8):
   for rank in (0,1):
    key=f'data/cases/{group}/observation/step{step}/rank{rank}/dump.json'
    d=json.loads(members[key]);assert d['task']=='statistics' and d['level']=='mix' and len(d['data'])>100
 r=json.loads((R/'inference_result.json').read_bytes());runs=r['runs']
 def sig(stage):
  rr=sorted(runs[stage]['ranks'],key=lambda v:v['rank']);assert [x['rank'] for x in rr]==[0,1]
  s=[x['logits_sha256'] for x in rr];assert all(len(x)==1 and len(x[0])==8 for x in s);return s
 assert sig('baseline')==sig('restored')
 assert sig('fault')==sig('fault_plain') and sig('baseline')!=sig('fault')
 plain=[s for s in runs if s.startswith('baseline_plain')];assert sig('baseline')==sig(plain[-1])
 assert r['enable']['exit_code']==r['clean']['exit_code']==r['audit']['exit_code']==0
 for rank in runs['fault']['ranks']:
  s=rank['status'];assert len(s['targets'])==64 and not s['failure'] and not s['audit']['recovery_required']
  assert all(t['applied']==1024//64 and t['consumed']==1024//64 and t['failed']==0 for t in s['targets'])
 for rank in r['audit']['ranks']:
  v=rank['value'];assert v['owner'] is None and not v['recovery_required']
  assert all(v[k]==0 for k in ['active_hooks','kv_leases','method_pins','snapshots','native_regions','pending'])
 if a.extract_to:
  dest=pathlib.Path(a.extract_to).resolve();assert not dest.exists();dest.mkdir(parents=True)
  for n,b in members.items():
   p=(dest/n).resolve();assert p.is_relative_to(dest);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 print(json.dumps(dict(status='PASSED',archives=2,windows=32,original_triplet_files=96,files=len(members),bytes=total,
  originals_unchanged=True,web_matches_archives=True,observer_transparent=True,recovery_logits_exact=True),indent=2))
if __name__=='__main__':main()
