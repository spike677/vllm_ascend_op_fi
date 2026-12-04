#!/bin/bash
set -euo pipefail
test ! -e /opt/dcatpfi-r2
test ! -e /opt/tool_0113_r2/dcat
test ! -e /run/dcatpfi/current/index.json
/root/miniconda3/bin/python -S - <<'PY'
import hashlib,json,pathlib,shutil,zipfile
assert shutil.disk_usage('/home').free >= 15*1024**3
root=pathlib.Path('/opt/dcatpfi-r2');root.mkdir(mode=0o700)
archive=pathlib.Path('/home/dcat-q38-full-20261201/r2-releasecheck-1796372256817670900/input.zip')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='643cf3cb1ed6cca9e083d33d612ecfcbf6db2383988a4c9b97ec8b0555d2d7c5'
shutil.copyfile(archive,root/'r2.zip')
r=root/'release';r.mkdir()
with zipfile.ZipFile(archive) as z:
 for n in z.namelist():assert (r/n).resolve().is_relative_to(r)
 z.extractall(r)
assert hashlib.sha256((r/'manifest.json').read_bytes()).hexdigest()=='8597d087bd810bfa4392c87032e97dd22761c42cbf5c6cf962ce0cbc3a52df54'
m=json.loads((r/'manifest.json').read_bytes())
for f in m['files']:assert hashlib.sha256((r/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
for p in ('ops','ops/logs','evidence','row6-evidence'): (root/p).mkdir(mode=0o700)
e=pathlib.Path('/opt/tool_0113_r2/dcat');e.mkdir(parents=True)
shutil.copy2(r/'host-entry/dcat',e/'dcat');(e/'dcat').chmod(0o755)
(e/'cfe.cnf').write_bytes(b'')
print(json.dumps({'verified_files':len(m['files']),'source_commit':m['source_commit'],'release':str(r),'home_free_gib':shutil.disk_usage('/home').free/1024**3}))
PY
