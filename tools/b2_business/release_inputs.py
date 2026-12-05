"""Read immutable r4 assets, checking its published manifest before reuse."""
import hashlib,json,subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
COMMIT='fbfe31b42f6de63e756ee67c091ca3e1ef6aec56'
PREFIX='releases/blue-q38-a2-v1-p5-b1-20261204-r4/'
MANIFEST_SHA256='2ecc2c82000e471e0a43491abda73f3e3a3db7ffb8f2cfd31d38a3f7435aef2f'

def blob(name):return subprocess.check_output(['git','show',COMMIT+':'+PREFIX+name],cwd=ROOT)

def manifest():
    raw=blob('manifest.json')
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA256:raise ValueError('FROZEN_R4_MANIFEST_CHANGED')
    return json.loads(raw)

def read(name):
    spec=next(x for x in manifest()['files'] if x['path']==name);raw=blob(name)
    if len(raw)!=spec['bytes'] or hashlib.sha256(raw).hexdigest()!=spec['sha256']:raise ValueError('FROZEN_R4_ASSET_CHANGED:'+name)
    return raw

def copy_assets(output):
    output=Path(output);files=[]
    for spec in manifest()['files']:
        name=spec['path']
        if not name.startswith(('host-entry/','demo/')) and name not in ('tools/host_setup.sh','tools/rollback.sh'):continue
        raw=blob(name)
        if len(raw)!=spec['bytes'] or hashlib.sha256(raw).hexdigest()!=spec['sha256']:raise ValueError('FROZEN_R4_ASSET_CHANGED:'+name)
        p=output/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw);files.append(spec)
    return dict(source_commit=COMMIT,manifest_sha256=MANIFEST_SHA256,files=files)
