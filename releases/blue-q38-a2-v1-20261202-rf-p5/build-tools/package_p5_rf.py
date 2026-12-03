from pathlib import Path
import json,hashlib,shutil,zipfile,sys,subprocess
b=Path('experiments/q38_a2_full_20261201');docs=Path('docs/worker_core_v1/q38_a2_full_20261201')
registration=Path(sys.argv[1]);out=Path(sys.argv[2]);assert not out.exists()
def load(p):return json.loads(Path(p).read_bytes())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def save(p,v):
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def cp(src,dst):
 src=Path(src);dst=out/dst;dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();shutil.copyfile(src,dst);assert sha(src)==sha(dst)
status=load(registration/'49-variant-status.json');review=load(b/'RF-final-registration-review-r6.json')
assert review['status']=='RF_L3_VERIFIED' and status['counts']==dict(FORMAL_PASS=48,E0=0,NOT_APPLICABLE=0,V1_CLOSED=1)
assert load(b/'RF-48-final-bundle-index-r6.json')['status']=='ALL_FINAL_RELEASE_CHAINS_VERIFIED'
assert load(b/'P5-final-rf-originals-r6-index.json')['all_registration_objects_covered']
out.mkdir(parents=True)
candidate=b/'evidence/release-1dcadf47-r6';cm=load(candidate/'candidate-manifest.json')
for row in cm['files']:
 src=candidate/row['path'];assert sha(src)==row['sha256'];cp(src,Path('candidate')/row['path'])
cp(candidate/'candidate-manifest.json','candidate/candidate-manifest.json');cp(candidate/'SHA256SUMS','candidate/SHA256SUMS')
prep=b/'evidence/P5-R6-artifact-preparation';pm=load(b/'P5-R6-artifacts-preparation.json')
for name,row in pm['files'].items():
 src=prep/name;assert sha(src)==row['sha256'];cp(src,name)
for p in registration.iterdir():
 if p.is_file():cp(p,Path('registration')/p.name)
for p in docs.iterdir():
 if p.is_file() and (p.name.startswith('v1-') or p.name in ('p4-regression-plan.json','text-profile-reviewed-results.md','b8-8k-profile-reviewed-results.md','vision-profile-reviewed-results.md','communication-profile-reviewed-results.md')):cp(p,Path('docs')/p.name)
reports=set()
for glob in ('RF-*.json','R6-*-review.json','R6-*-summary.json','R6-*-environment.json','R1-*-summary.json','R1-*-environment.json','R1-R6-impact-review.json','R6-R6-source-comparison.json','P5-*-index.json','P5-isolated-wheel-review-preflight.json','P5-local-path-repair.json','P5-final-record-audit.json','release-1dcadf47-*.json','install-1dcadf47-check.json','cpu-1796239763972778500.json','R5-latest-cpu-preflight-D060.json','R6-alias-v1-closed.json','R6-alias-closed-census-effects.json'):
 reports.update(b.glob(glob))
for p in sorted(reports):cp(p,Path('reports')/p.name)
for p in (b/'evidence/RF-pilot-registration-validation').iterdir():
 if p.is_file():cp(p,Path('reports/pilot-registration-validation')/p.name)
for stage in ('pilot','text','dual','vision','comm'):
 cp(b/('evidence/release-environment-rf-'+stage+'-20261202/environment.json'),Path('environments')/(stage+'.json'))
for name in ('assemble_rf_bundle_index.py','assemble_final_records.py','archive_final_rf_originals.py','package_p5_rf.py','write_final_p5_docs.py'):
 cp(b/('evidence/'+name),Path('build-tools')/name)
cp(b/'evidence/verify_p5_delivery.py','verify_delivery.py')
readme=docs/'P5-one-page-summary.md';assert readme.exists();cp(readme,'README.md')
files=[dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file()]
manifest=dict(schema='dcat.q38.p5.delivery.v1',status='P5_A2_026_FINAL',source_commit=cm['source_commit'],candidate_release_commit='a7541815bd2a81572a0dec8d9faafabda8a27479',candidate_tag='blue-q38-a2-v1-candidate-20261202-r6',delivery_tag='blue-q38-a2-v1-rf-p5-20261202',implementation_sha256=status['implementation_sha256'],counts=status['counts'],files=files,original_archives=[load(b/'P5-acceptance-originals-r6-index.json')['archive'],load(b/'P5-final-rf-originals-r6-index.json')['archive']],scope='A2 Ascend910B4 / CANN9.1 / vLLM0.26 / Qwen3.8 W8A8 / TP2 eager; exact identities and per-profile ranges only',qualification_source='registration/l3.json; historical candidate_manifest remains unchanged')
save(out/'manifest.json',manifest)
with (out/'SHA256SUMS').open('x',encoding='utf8',newline='\n') as f:
 for row in files:f.write(row['sha256']+'  '+row['path']+'\n')
 f.write(sha(out/'manifest.json')+'  manifest.json\n')
zipout=out.parent/(out.name+'.zip');assert not zipout.exists()
with zipfile.ZipFile(zipout,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(out.rglob('*')):
  if p.is_file():z.write(p,p.relative_to(out).as_posix())
with zipfile.ZipFile(zipout) as z:
 for row in files:assert hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256']
 assert hashlib.sha256(z.read('manifest.json')).hexdigest()==sha(out/'manifest.json')
save(b/'P5-delivery-verification.json',dict(status='P5_CORE_ZIP_BYTES_VERIFIED',files=len(files),zip=dict(path=zipout.as_posix(),bytes=zipout.stat().st_size,sha256=sha(zipout)),manifest=dict(path=(out/'manifest.json').as_posix(),sha256=sha(out/'manifest.json')),source_commit=cm['source_commit'],implementation_sha256=status['implementation_sha256'],counts=status['counts'],original_archives=manifest['original_archives']))
print(json.dumps(load(b/'P5-delivery-verification.json')),flush=True)
