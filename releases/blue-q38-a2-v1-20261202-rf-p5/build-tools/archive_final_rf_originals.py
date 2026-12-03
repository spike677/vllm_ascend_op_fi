from pathlib import Path
import json,hashlib,zipfile,sys
b=Path('experiments/q38_a2_full_20261201');registration=Path(sys.argv[1])
def load(p):return json.loads(Path(p).read_bytes())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
first=load(b/'P5-acceptance-originals-r6-index.json');old={x['sha256'] for x in first['sources']};objects={};sources=[]
def add(p,expected=None):
 p=Path(p);h=sha(p);assert expected is None or h==expected,str(p)
 sources.append(dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=h,archive_part=1 if h in old else 2))
 if h not in old:objects.setdefault(h,p)
for p in (registration/'originals').iterdir():add(p,p.name)
for row in load(b/'RF-48-final-bundle-index-r6.json')['items']:
 add(Path(row['bundle'])/'final-record.json');add(row['review']['path'],row['review']['sha256'])
for label in ('RF-pilot-controls','RF-text-window-controls','RF-dual-window-controls','RF-vision-window-controls','RF-comm-window-controls'):
 for p in (b/('evidence/'+label)).rglob('*'):
  if p.is_file():add(p)
for p in b.glob('RF-*-review.json'):add(p)
for stage in ('pilot','text','dual','vision','comm'):
 for p in (b/('evidence/release-environment-rf-'+stage+'-20261202')).rglob('*'):
  if p.is_file():add(p)
out=b/'evidence/P5-final-rf-originals-r6.zip';assert not out.exists()
print(json.dumps(dict(new_objects=len(objects),uncompressed_bytes=sum(p.stat().st_size for p in objects.values()))),flush=True)
with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for h,p in sorted(objects.items()):z.write(p,'originals/'+h)
with zipfile.ZipFile(out) as z:
 assert len(z.namelist())==len(objects)
 for name in z.namelist():
  h=hashlib.sha256()
  with z.open(name) as f:
   for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
  assert h.hexdigest()==name.split('/')[-1]
required={p.name for p in (registration/'originals').iterdir()};assert required<=old|set(objects)
v=dict(status='RF_EVIDENCE_ARCHIVE_BYTES_VERIFIED',archive=dict(path=out.as_posix(),bytes=out.stat().st_size,sha256=sha(out)),objects=len(objects),uncompressed_bytes=sum(p.stat().st_size for p in objects.values()),first_archive=first['archive'],sources=sources,registration_objects=len(required),all_registration_objects_covered=True,restore='Extract both archives into registration/; entries resolve to registration/originals/<sha256>.')
with (b/'P5-final-rf-originals-r6-index.json').open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2);f.write('\n')
print(json.dumps(dict(status=v['status'],archive=v['archive'],objects=v['objects'])),flush=True)
