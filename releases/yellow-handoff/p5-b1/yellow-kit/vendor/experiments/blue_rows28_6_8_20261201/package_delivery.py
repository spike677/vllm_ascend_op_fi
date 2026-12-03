"""Deliver the exact h7 source snapshot with explicit partial/closed dispositions."""
import argparse,hashlib,json,subprocess,tarfile,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def data(x):return (json.dumps(x,indent=2)+'\n').encode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert json.loads((HERE/'h7-review.json').read_bytes())['status']=='PASSED_BLUE_COMBINATION'
    assert json.loads((HERE/'cpu.json').read_bytes())['exit_code']==0
    files={}
    with tarfile.open(HERE/'evidence/h7/source.tar.gz','r:gz') as tar:
        for m in tar:
            assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
            files['source/'+m.name]=tar.extractfile(m).read()
    manifest=json.loads(files['source/source_manifest.json'])
    for n,item in manifest.items():
        raw=files['source/'+n];assert sha(raw)==item['sha256'] and len(raw)==item['bytes']
        if n.startswith(('src/','fault_injection/')):assert (REPO/n).read_bytes()==raw,'UNTESTED_RUNTIME_CHANGE:'+n
    for n in ('cpu.json','row28-cpu.json','h5-review.json','h7-review.json','row8-cp-review.json','shared-byte-comparison.json','window-evidence.json'):
        files['validation/'+n]=(HERE/n).read_bytes()
    for attempt in ('h1','h3','h5','h6','h7'):
        root=HERE/'evidence'/attempt
        for n in ('source_manifest.json','launch.json','exit.json','isolation.jsonl','retained-originals.json','evidence/report.json','network-comparison.json','evidence/native-build.json'):
            f=root/n
            if f.exists():files['validation/'+attempt+'/'+n]=f.read_bytes()
    for f in (REPO/'docs/worker_core_v1').glob('rows28_6_8_20261201*.md'):files['docs/'+f.name]=f.read_bytes()
    for n in ('preflight_r2.py','review_product.py','review_cp.py','test_row6_context.py','test_row28_partition.py'):
        files['validation-tools/'+n]=(HERE/n).read_bytes()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    files['delivery.json']=data(dict(schema='blue.rows28_6_8.delivery.v1',source_commit=commit,
        baseline_commit='70085a6663d0b71a6959342539631a3bdefddab9',source_attempt='h7',
        source_manifest_sha256=sha(files['source/source_manifest.json']),
        disposition={'row6':'BLUE_COMBINATION_PASSED_A3_CLOSED','row28':'CANDIDATE_EFFECT_PASSED_ORIGINAL_B8_TILING_UNPROVEN_CLOSED','row8':'CURRENT_COMBINATION_CP_UNSUPPORTED_AWAIT_DECISION'},
        automatic_site_registration=False,qualification_granted=False,
        raw_evidence_root='/home/dcat-blue-rows28-6-8-20261201',
        note='Snapshot source bytes are the tested h7 input. Validation-only tools and handoff documents were finalized afterwards; their hashes are in manifest.json.'))
    index={n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(files.items())}
    files['manifest.json']=data(index)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'.gitattributes').write_bytes(b'* -text\n')
    target=a.out/'blue-rows28-6-8-20261201-r2.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,b in sorted(files.items()):
            info=zipfile.ZipInfo(n,date_time=(2026,12,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,b)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for n,b in files.items():assert z.read(n)==b
    for n in ('manifest.json','delivery.json'):(a.out/n).write_bytes(files[n])
    sums=''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in (target,a.out/'manifest.json',a.out/'delivery.json'))
    (a.out/'SHA256SUMS').write_bytes(sums.encode());print(sums)
if __name__=='__main__':main()
