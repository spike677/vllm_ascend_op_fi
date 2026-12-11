"""Record candidate/worktree agreement and the preserved r8 reader bytes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
BASELINE='22b61f47e3ddcb98b7d58d6e315a1153603a481d'


def main(product,revision):
    product=Path(product)
    candidate=ROOT/'.codex-tmp/contracts-candidates'/revision
    identity=json.loads((candidate/'prepare.json').read_bytes())
    manifest=json.loads((candidate/'source-manifest.json').read_bytes())
    mismatches=[name for name,digest in manifest.items()
        if hashlib.sha256((product/name).read_bytes()).hexdigest()!=digest]
    assert not mismatches,mismatches
    cpu_path=candidate/'cpu.json';cpu=json.loads(cpu_path.read_bytes())
    assert cpu['status']=='PASSED' and cpu['failures']==0 and cpu['errors']==0
    assert set(cpu['files'])<=set(manifest),'CPU_FILE_OUTSIDE_SOURCE_MANIFEST'
    assert all(manifest[name]==digest for name,digest in cpu['files'].items()),'CPU_SOURCE_DRIFT'
    preserved={}
    for name in ('reviewed_component_readers.py','runner_control.py','request_state_reset.py','daily_recovery.py'):
        path='fault_injection/b3/'+name
        previous=subprocess.run(['git','-c','core.bare=false','show',BASELINE+':'+path],
            cwd=product,check=True,capture_output=True).stdout
        actual=(product/path).read_bytes()
        assert actual==previous,path
        preserved[path]=hashlib.sha256(actual).hexdigest()
    checks={}
    for image in ('026','qwen4'):
        path=candidate/('daily-install-'+image+'-r3/check.json')
        value=json.loads(path.read_bytes())
        assert value['status']=='PASSED' and value['source_manifest_sha256']==identity['source_manifest_sha256']
        checks[image]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),base_tests=value['tests'],p3_core=value['p3_core'])
    record=dict(candidate=identity,worktree_all_files_equal=True,files=len(manifest),baseline=BASELINE,
        preserved=preserved,installed_checks=checks,qualification_granted=False,
        cpu=dict(sha256=hashlib.sha256(cpu_path.read_bytes()).hexdigest(),**{k:v for k,v in cpu.items() if k!='files'}))
    path=DOC/(revision+'-identity.json');path.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(path=str(path),files=len(manifest),preserved=len(preserved))))


if __name__=='__main__':main(*sys.argv[1:])
