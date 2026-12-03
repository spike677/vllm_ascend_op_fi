import argparse,hashlib,json,shutil,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--base-registration',type=Path);p.add_argument('--review-chains',action='store_true');a=p.parse_args()
r=Path(__file__).resolve().parent
for e in json.loads((r/'manifest.json').read_bytes())['files']:
 f=(r/e['path']).resolve();assert r in f.parents
 assert f.stat().st_size==e['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==e['sha256'],e['path']
print('DELTA_BYTES_VERIFIED',flush=True)
if a.base_registration:
 for f in (a.base_registration/'originals').iterdir():
  target=r/'registration/originals'/f.name
  if target.exists():continue
  assert hashlib.sha256(f.read_bytes()).hexdigest()==f.name,f.name
  shutil.copyfile(f,target)
if a.review_chains:
 sys.path.insert(0,str(r/'reviewer'))
 from dcatpfi_tools.records import verify_l3,verify_evidence
 records=json.loads((r/'registration/l3.json').read_bytes())['records'];assert len(records)==49;verify_l3(records)
 for record in records:
  assert verify_evidence(record,r/'registration')['status']=='PASSED';print('CHAIN_VERIFIED',record['mechanism'],flush=True)
 print('ALL_49_CHAINS_VERIFIED',flush=True)
