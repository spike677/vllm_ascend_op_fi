"""Build a self-contained kit; never rebuild or change the frozen P5-B.1 ZIP."""
import hashlib,json,subprocess,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
KIT=ROOT/'releases/yellow-handoff/p5-b1/yellow-kit'

def main():
    files=[]
    for p in sorted(KIT.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or p.name=='kit-manifest.json':continue
        if p.suffix=='.py':compile(p.read_bytes(),str(p),'exec')
        files.append(dict(path=p.relative_to(KIT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    manifest=dict(schema='dcat.yellow.kit.v1',version='P5-B.1',product_tag='blue-q38-a2-v1-p5-b1-20261203-r1',
        files=files,product_implementation_changed=False,readiness='NOT_READY_UNTIL_EXACT_KIT_A2_VERIFICATION')
    (KIT/'kit-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    archive=KIT.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for r in files:z.write(KIT/r['path'],r['path'])
        z.write(KIT/'kit-manifest.json','kit-manifest.json')
    result=dict(kit_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((KIT/'kit-manifest.json').read_bytes()).hexdigest(),files=len(files),bytes=archive.stat().st_size)
    print(json.dumps(result))

if __name__=='__main__':main()
