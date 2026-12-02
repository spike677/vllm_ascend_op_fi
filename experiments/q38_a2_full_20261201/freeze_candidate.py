"""Prepare an implementation candidate; NPU closure is an explicit later gate."""
import argparse,hashlib,json,subprocess,zipfile
from pathlib import Path
from dcatpfi_tools.frozen_identity import implementation_manifest,digest
from frozen_snapshot import NATIVE_FILES


def build(repo,candidate,install,native,cpu):
    check=json.loads(install.read_bytes())
    if not check.get('passed') or check.get('device_mapped') is not False:raise ValueError('NO_DEVICE_INSTALL_REQUIRED')
    cm=json.loads((candidate/'candidate-manifest.json').read_bytes())
    if cm['source_commit']!=check['source_commit']:raise ValueError('INSTALL_COMMIT_MISMATCH')
    paths={role:native/name for role,name in NATIVE_FILES.items()}
    manifest=implementation_manifest(repo,paths);installed=[]
    for wheel in sorted((candidate/'wheels').glob('*.whl')):
        with zipfile.ZipFile(wheel) as z:
            for name in z.namelist():
                if '.dist-info/' in name or name.endswith('/'):continue
                source=next((p for p in (name,'src/'+name,'fault39/src/'+name) if p in manifest['files']),None)
                if source is None:raise ValueError('INSTALLED_FILE_NOT_IN_IMPLEMENTATION:'+name)
                if hashlib.sha256(z.read(name)).hexdigest()!=manifest['files'][source]['sha256']:
                    raise ValueError('WHEEL_VS_CURRENT_IMPLEMENTATION_MISMATCH:'+source)
                installed.append(source)
    manifest=implementation_manifest(repo,paths,installed_sources=installed)
    checked=json.loads(cpu.read_bytes())
    if checked.get('exit_code')!=0:raise ValueError('CPU_GATE_NOT_PASSED')
    for name,sha in checked['files'].items():
        if name in manifest['files'] and manifest['files'][name]['sha256']!=sha:
            raise ValueError('CPU_VS_IMPLEMENTATION_MISMATCH:'+name)
    return dict(state='PREPARED_NOT_FROZEN_AWAIT_FINAL_REGRESSION',implementation_sha256=digest(manifest),manifest=manifest,
        source_commit=cm['source_commit'],installation=dict(path=str(install),sha256=hashlib.sha256(install.read_bytes()).hexdigest(),installed_source_files=sorted(installed)),
        cpu=dict(path=str(cpu),sha256=hashlib.sha256(cpu.read_bytes()).hexdigest()),
        qualification_granted=False,final_identity_regression_required=49)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);p.add_argument('--install',type=Path,required=True)
    p.add_argument('--native',type=Path,required=True);p.add_argument('--cpu',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    repo=Path(__file__).resolve().parents[2];r=build(repo,a.candidate,a.install,a.native,a.cpu)
    a.output.write_text(json.dumps(r,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(dict(state=r['state'],implementation_sha256=r['implementation_sha256'],files=len(r['manifest']['files']),installed_files=len(r['installation']['installed_source_files']))))
