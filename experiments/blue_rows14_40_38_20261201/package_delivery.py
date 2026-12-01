"""Package the exact final NPU snapshot and reviewed evidence; no qualification."""
import argparse,hashlib,json,subprocess,tarfile,zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def data(value):return (json.dumps(value,indent=2)+'\n').encode()

def main():
    p=argparse.ArgumentParser();p.add_argument('--row40',required=True);p.add_argument('--native',required=True);p.add_argument('--native-negative',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    attempts=['h7','h8','h13',a.row40,a.native,a.native_negative]
    for name in ['h7','h13',a.row40,a.native]:
        assert json.loads((HERE/(name+'-review.json')).read_bytes())['status']=='PASSED',name
    snapshot=HERE/'evidence'/a.native
    files={}
    with tarfile.open(snapshot/'source.tar.gz','r:gz') as tf:
        for m in tf.getmembers():
            assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
            files['source/'+m.name]=tf.extractfile(m).read()
    manifest=json.loads(files['source/source_manifest.json'])
    for name,identity in manifest.items():
        raw=files['source/'+name];assert len(raw)==identity['bytes'] and sha(raw)==identity['sha256'],name
        current=HERE/name[5:] if name.startswith('demo/') else REPO/name
        if current.exists():assert current.read_bytes()==raw,'UNTESTED_SOURCE_CHANGE:'+name
    for name in attempts:
        for suffix in ['-review.json','-evidence.json']:
            f=HERE/(name+suffix)
            if f.exists():files['validation/'+f.name]=f.read_bytes()
        for leaf in ['exit.json','launch.json','isolation.jsonl','preflight-no-device.json','evidence/native-build.json']:
            f=HERE/'evidence'/name/leaf
            if f.exists():files['validation/'+name+'/'+leaf]=f.read_bytes()
        files['validation/'+name+'/source_manifest.json']=(HERE/'evidence'/name/'source_manifest.json').read_bytes()
    with tarfile.open(HERE/'evidence/h13/source.tar.gz','r:gz') as tf:
        files['validation/h13/original-kv_rows_product.py']=tf.extractfile('demo/kv_rows_product.py').read()
    for name in ['cpu-range.json','shared-byte-comparison.json','intake.json','tested-source-comparison.json','handoff-syntax.json']:
        files['validation/'+name]=(HERE/name).read_bytes()
    for f in (REPO/'docs/worker_core_v1').glob('rows14_40_38_20261201*.md'):files['docs/'+f.name]=f.read_bytes()
    code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    files['delivery.json']=data(dict(schema='blue.rows14_40_38.delivery.v1',source_commit=code_commit,source_attempt=a.native,source_manifest_sha256=sha(files['source/source_manifest.json']),attempts=attempts,qualification='BLUE_COMBINATION_ONLY_A3_REACCEPTANCE_REQUIRED',raw_evidence='Preserved under experiments/blue_rows14_40_38_20261201/evidence and /home/dcat-blue-rows14-40-38-20261201; per-file SHA in validation.'))
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'.gitattributes').write_bytes(b'* -text\n')
    index={name:dict(bytes=len(raw),sha256=sha(raw)) for name,raw in sorted(files.items())}
    files['manifest.json']=data(index)
    target=a.out/'blue-rows14-40-38-20261201.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,raw in sorted(files.items()):
            i=zipfile.ZipInfo(name,date_time=(2026,12,1,0,0,0));i.compress_type=zipfile.ZIP_DEFLATED;z.writestr(i,raw)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert all(z.read(name)==raw for name,raw in files.items())
    (a.out/'manifest.json').write_bytes(files['manifest.json']);(a.out/'delivery.json').write_bytes(files['delivery.json'])
    sums=''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in [target,a.out/'manifest.json',a.out/'delivery.json'])
    (a.out/'SHA256SUMS').write_bytes(sums.encode());print(sums)

if __name__=='__main__':main()
