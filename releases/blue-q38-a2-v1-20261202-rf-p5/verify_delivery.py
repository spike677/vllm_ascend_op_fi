"""Verify P5 bytes and optionally restore hashed originals for offline review."""
import argparse,hashlib,json,re,zipfile
from pathlib import Path

def file_sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--core-dir',type=Path,required=True);p.add_argument('--archives',type=Path,nargs=2);p.add_argument('--restore-originals',action='store_true');p.add_argument('--review-chains',action='store_true');a=p.parse_args()
 root=a.core_dir.resolve();manifest=json.loads((root/'manifest.json').read_bytes())
 for row in manifest['files']:
  target=(root/row['path']).resolve();assert root in target.parents,'OUTSIDE_CORE_DIRECTORY'
  assert target.stat().st_size==row['bytes'] and file_sha(target)==row['sha256'],row['path']
 print('CORE_BYTES_VERIFIED',len(manifest['files']),flush=True)
 if a.restore_originals:assert a.archives,'BOTH_ORIGINAL_ARCHIVES_REQUIRED'
 if a.archives:
  assert len(manifest['original_archives'])==2
  for archive,expected in zip(a.archives,manifest['original_archives']):
   assert archive.stat().st_size==expected['bytes'] and file_sha(archive)==expected['sha256'],str(archive)
   with zipfile.ZipFile(archive) as z:
    names=z.namelist();assert len(names)==len(set(names))
    for name in names:
     assert re.fullmatch(r'originals/[0-9a-f]{64}',name),name
     if not a.restore_originals:continue
     target=root/'registration'/name;target.parent.mkdir(parents=True,exist_ok=True)
     if target.exists():assert file_sha(target)==name.split('/')[-1];continue
     h=hashlib.sha256()
     with z.open(name) as src,target.open('xb') as dst:
      for data in iter(lambda:src.read(8*1024*1024),b''):h.update(data);dst.write(data)
     assert h.hexdigest()==name.split('/')[-1],name
   print('ORIGINAL_ARCHIVE_VERIFIED',archive.name,flush=True)
 if a.review_chains:
  from dcatpfi_tools.records import verify_l3,verify_evidence
  reg=root/'registration';records=json.loads((reg/'l3.json').read_bytes())['records'];verify_l3(records)
  for row in records:
   assert verify_evidence(row,reg)['status']=='PASSED';print('CHAIN_VERIFIED',row['mechanism'],flush=True)
  print('ALL_CHAINS_VERIFIED',len(records),flush=True)

if __name__=='__main__':main()
