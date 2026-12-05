"""Create an exact standalone pilot source package, without published files."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
output = Path(sys.argv[1]).resolve()
output.mkdir(parents=True, exist_ok=False)
subprocess.run([sys.executable, str(Path(__file__).with_name('run_cpu.py')), str(output/'cpu.json')], check=True)
paths = []
for directory in ('experiments/b3_pilot_20261205',):
    paths += sorted((ROOT/directory).rglob('*.py'))
paths = [p for p in paths if '__pycache__' not in p.parts]
manifest = {str(p.relative_to(ROOT)).replace('\\','/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
raw = json.dumps(manifest, sort_keys=True, indent=2).encode()
(output/'source-manifest.json').write_bytes(raw)
with tarfile.open(output/'input.tar.gz', 'w:gz') as archive:
    for name in manifest:
        archive.add(ROOT/name, arcname=name, recursive=False)
    archive.add(output/'source-manifest.json', arcname='source-manifest.json')
receipt = dict(source_manifest_sha256=hashlib.sha256(raw).hexdigest(),
               archive_sha256=hashlib.sha256((output/'input.tar.gz').read_bytes()).hexdigest(),
               files=len(manifest), source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
               dirty_candidate=True, cpu_receipt_sha256=hashlib.sha256((output/'cpu.json').read_bytes()).hexdigest())
(output/'prepare.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt))
