"""Test the exact staged wheel and installed V1 source inside a pinned image without any NPU."""
from image_stage import ROOT,P,identity,remote,sys,hashlib,json
def main(key):
    assert key in ('v1a','v1b','v4')
    m=identity(key)
    expected='9a7092b0a88a40692c6e4f7bae31dace61a01de7213ae94af909e597bdaa5ea6' if key=='v1b' else '7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e'
    revision='k' if key!='v4' else 'l'
    old=ROOT/f'.codex-tmp/contracts-candidates/p3-core-idle-{revision}-20261212/daily-install-qwen4-r3'
    cmd=json.loads((old/'launch.json').read_bytes())['command']
    i=cmd.index('--name')
    cmd[i+1]='dcat-v1-'+key+'-installed-1212-'+revision
    cmd[2:2]=['--runtime','runc']
    target='/home/dcat-q38-full-20261201/weekend-20261211/image-'+key+'-1212/installed-'+revision
    cmd[next(i for i,x in enumerate(cmd) if x.endswith(':/output'))]=target+':/output'
    cmd[-2]=m['config_id']
    check="""import importlib.util, pathlib, hashlib,json
from fault_injection.b3.source_contracts import check_source_contract
from fault_injection.b3.reviewed_runner_contracts import CONTRACTS
from demoncat.runtime.vllm_ascend.worker_extension.b3_extension import B3Extension
base=pathlib.Path(importlib.util.find_spec("vllm_ascend").origin).parent
f=base/("worker/v1/model_runner.py" if (base/"worker/v1/model_runner.py").exists() else "worker/model_runner_v1.py")
proof=check_source_contract(f,CONTRACTS["stored_batch"])
pathlib.Path('/output/c37.json').write_text(json.dumps(proof,indent=2))
assert proof["admissible"] and proof["actual_sha256"]==%r
"""%expected
    check+=f'''import os
os.environ['DCAT_IMAGE_DIGEST']={m["config_id"]!r}
from dcatpfi_tools.b3_host_entry import api_components
api, _, _, _, _, protocol=api_components()
assert api.__name__=="vllm.entrypoints.launchers.api_server.entry"
assert protocol=="vllm.entrypoints.serve.engine.protocol"
pathlib.Path("/output/host.json").write_text(json.dumps(dict(api=api.__name__,protocol=protocol)))
'''
    script=(old/'run.sh').read_text().replace('set +e',"export VLLM_USE_V2_MODEL_RUNNER=0\npython -P - <<'PY'\n"+check+"PY\nset +e")
    sha=hashlib.sha256((old.parent/"source-manifest.json").read_bytes()).hexdigest()
    code="""import json,pathlib,subprocess,hashlib,shutil
p=pathlib.Path(target)
source=pathlib.Path(next(v.split(':')[0] for v in cmd if v.endswith(':/candidate:ro')))/'source-manifest.json'
assert hashlib.sha256(source.read_bytes()).hexdigest()==sha
assert shutil.disk_usage('/home').free>=10*1024**3
actual=json.loads(subprocess.check_output(['docker','image','inspect',cmd[-2]]))[0]
assert actual['Id']==cmd[-2] and actual['Architecture']=='arm64' and any(d.endswith('@'+digest) for d in actual['RepoDigests'])
p.mkdir(parents=True,exist_ok=False)
(p/'run.sh').write_text(script)
(p/'launch.json').write_text(json.dumps(cmd))
with (p/'run.log').open('wb') as f:
 result=subprocess.run(cmd,stdout=f,stderr=f,timeout=830)
files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.is_file()}
(p/'SHA256SUMS.json').write_text(json.dumps(files,indent=2))
print(json.dumps(dict(code=result.returncode,hashes=files,tail=(p/'run.log').read_text()[-250:])))
"""
    result=json.loads(remote('sha='+repr(sha)+'\ndigest='+repr(m['arm64_manifest_digest'])+'\ncmd='+repr(cmd)+'\nscript='+repr(script)+'\ntarget='+repr(target)+'\n'+code))
    import subprocess
    local=old.parent/('install-'+key)
    local.mkdir()
    subprocess.run(['scp','-q','npu-dual:'+target+'/*',str(local)],check=True)
    for n,h in result['hashes'].items():assert hashlib.sha256((local/n).read_bytes()).hexdigest()==h
    print(result['code'],result['tail'])
    assert result['code']==0
    check=json.loads((local/'check.json').read_bytes())
    assert check['status']=='PASSED' and check['no_devices'] and not check['source_imports']
    report=dict(source_manifest_sha256=sha,image=m['config_id'],result=result['hashes'],c37=json.loads((local/'c37.json').read_bytes()),
                installed_tests=check['tests'],p3=check['p3_core'],device_verified=False)
    (P/('v1-install-'+key+'-'+revision+'.json')).write_bytes((json.dumps(report,indent=2)+'\n').encode())
if __name__=='__main__':main(sys.argv[1])

