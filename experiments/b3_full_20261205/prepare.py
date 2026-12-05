"""Build an additive candidate wheel and fixed source archive; never publish."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]


def build(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    subprocess.run([sys.executable,str(Path(__file__).with_name('run_cpu.py')),str(output/'cpu.json')],check=True)
    receipt=json.loads((output/'cpu.json').read_bytes());manifest=receipt['files']
    raw=json.dumps(manifest,sort_keys=True).encode()
    assert hashlib.sha256(raw).hexdigest()==receipt['source_manifest_sha256']
    (output/'source-manifest.json').write_bytes(raw)
    version='0.0.0.dev1';distribution='dcatpfi_b3_candidate';info=distribution+'-'+version+'.dist-info'
    contents={}
    for name,sha in manifest.items():
        data=(ROOT/name).read_bytes();assert hashlib.sha256(data).hexdigest()==sha
        if name.startswith(('fault_injection/b3/','dcatpfi_tools/','src/')):
            contents[name.removeprefix('src/')]=data
    contents[info+'/METADATA']=('Metadata-Version: 2.1\nName: dcatpfi-b3-candidate\nVersion: '+version+'\nRequires-Python: >=3.10\n').encode()
    contents[info+'/WHEEL']=b'Wheel-Version: 1.0\nGenerator: b3-candidate\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
    contents[info+'/entry_points.txt']=b'[console_scripts]\ndcat-b3 = dcatpfi_tools.b3_cli:main\ndcatpfi-b3-registry = dcatpfi_tools.b3_registry:main\ndcatpfi-b3-serve = dcatpfi_tools.b3_serve:main\ndcatpfi-b3-effect = dcatpfi_tools.b3_effect:main\n'
    record=io.StringIO(newline='');writer=csv.writer(record)
    for name,data in sorted(contents.items()):
        writer.writerow([name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode(),len(data)])
    writer.writerow([info+'/RECORD','','']);contents[info+'/RECORD']=record.getvalue().encode()
    wheel=output/(distribution+'-'+version+'-py3-none-any.whl')
    with zipfile.ZipFile(wheel,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(contents.items()):archive.writestr(name,data)
    with tarfile.open(output/'input.tar.gz','w:gz') as archive:
        for name in manifest:archive.add(ROOT/name,arcname='source/'+name,recursive=False)
        for path in (output/'source-manifest.json',output/'cpu.json',wheel):archive.add(path,arcname=path.name,recursive=False)
    result=dict(source_manifest_sha256=receipt['source_manifest_sha256'],files=len(manifest),
                archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest(),
                wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),wheel=wheel.name,
                frozen=False,published=False)
    (output/'prepare.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':build(sys.argv[1])
