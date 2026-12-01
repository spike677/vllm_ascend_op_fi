"""Repackage the accepted named effect proxy; preserve r2 and h5/h7 originals."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def data(x):return (json.dumps(x,indent=2)+'\n').encode()
original=REPO/'releases/blue-rows28-6-8-20261201-r2/blue-rows28-6-8-20261201-r2.zip'
assert sha(original.read_bytes())=='d7903a7e6a30bcb133291821baaf557f549437517095aea39ebac6bc5349ae7f'
with zipfile.ZipFile(original) as z:files={n:z.read(n) for n in z.namelist()}
changes=[]
for name,path in [('source/fault_injection/sites/fia28_query_partition.py',REPO/'fault_injection/sites/fia28_query_partition.py'),('source/demo/row28_product.py',HERE/'row28_product.py')]:
    old=files[name];new=path.read_bytes();changes.append(dict(path=name,before_sha256=sha(old),after_sha256=sha(new)))
    files[name]=new
historical_manifest=files['source/source_manifest.json']
files['validation/h7/source_manifest.json']=historical_manifest
source_index={n[len('source/'):]:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(files.items()) if n.startswith('source/') and n!='source/source_manifest.json'}
files['source/source_manifest.json']=data(source_index)
files['validation/r2-to-r21-source-comparison.json']=data(dict(changed=changes,all_other_source_files_byte_identical=True,
    h7_source_manifest_sha256=sha(historical_manifest),new_source_manifest_sha256=sha(files['source/source_manifest.json']),new_npu_run=False))
for name in ('cpu.json','proxy-rename-review.json'):files['validation/'+name]=(HERE/name).read_bytes()
for f in (REPO/'docs/worker_core_v1').glob('rows28_6_8_20261201*.md'):files['docs/'+f.name]=f.read_bytes()
f=REPO/'docs/worker_core_v1/rows8_v4_census_plan_20261201.md';files['docs/'+f.name]=f.read_bytes()
for name in ('test_proxy_name.py','review_proxy_rename.py'):files['validation-tools/'+name]=(HERE/name).read_bytes()
prior=json.loads(files['delivery.json']);files['validation/r2-original-delivery.json']=files['delivery.json']
prior.update(schema='blue.rows28_6_8.delivery.v2',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
    source_attempt='h7 plus CPU-reviewed name-only transition; h5 evidence reuse explicitly approved',
    source_manifest_sha256=sha(files['source/source_manifest.json']),h7_source_manifest_sha256=sha(historical_manifest),
    disposition={'row6':'BLUE_COMBINATION_PASSED_A3_CLOSED','row28':'EFFECT_PROXY_PASSED_A2','row8':'QWEN_CLOSED_V4_CENSUS_PLAN_ONLY'},
    names={'logical':'28.fia.query_partition_proxy','external':'external.row28_legal_query32_proxy','historical_external':'external.row28_legal_query32','old_alias_retained':False},
    yellow_identity_round='r5; do not install into r4 identity 003294ac...',new_npu_run=False,
    note='r2 retained unchanged. h5/h7 historical manifests and receipts are immutable. Source rename comparison and CPU results support this new named effect proxy; no original B8 root reproduction claim.')
files['delivery.json']=data(prior);files.pop('manifest.json')
files['manifest.json']=data({n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(files.items())})
out=REPO/'releases/blue-rows28-6-8-20261201-r2.1';out.mkdir(exist_ok=False);(out/'.gitattributes').write_bytes(b'* -text\n')
target=out/'blue-rows28-6-8-20261201-r2.1.zip'
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for n,b in sorted(files.items()):
        info=zipfile.ZipInfo(n,date_time=(2026,12,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,b)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    for n,b in files.items():assert z.read(n)==b
for n in ('manifest.json','delivery.json'):(out/n).write_bytes(files[n])
sums=''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in (target,out/'manifest.json',out/'delivery.json'))
(out/'SHA256SUMS').write_bytes(sums.encode());print(sums)
