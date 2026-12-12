"""Offline verification of installed product, official API, groups and C37 sources."""
import hashlib,importlib.util,json,sys,os
from pathlib import Path
from dcatpfi_tools.b3_host_entry import api_components
from fault_injection.b3.official_v4 import IMAGE,SOURCES,reviewed
from fault_injection.b3.source_contracts import check_source_contract
from fault_injection.b3.reviewed_runner_contracts import CONTRACTS
from demoncat.runtime.vllm_ascend.worker_extension.b3_extension import B3Extension

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def require(value,code):
    if not value:raise RuntimeError(code)
def main(out):
    root=Path(__file__).resolve().parent
    require(IMAGE==os.environ['DCAT_IMAGE_DIGEST'] and reviewed(IMAGE),'IMAGE')
    files=json.loads((root/'candidate/source-manifest.json').read_bytes())
    installed={}
    for key,expected in files.items():
        if not key.endswith('.py') or not key.startswith(('src/','fault_injection/','dcatpfi_tools/')):continue
        mod=key.removeprefix('src/').removesuffix('.py').replace('/','.').removesuffix('.__init__')
        origin=Path(importlib.util.find_spec(mod).origin).resolve()
        require(root not in origin.parents and sha(origin)==expected,'INSTALL:'+mod)
        installed[mod]=expected
    observed={}
    for key,expected in SOURCES.items():
        package,name=key.split('/',1)
        origin=Path(importlib.util.find_spec(package).origin).parent/name
        observed[key]=sha(origin) if origin.is_file() else None
    (out/'sources.json').write_text(json.dumps(observed,indent=2))
    require(observed==SOURCES,'FRAMEWORK_SOURCE_DRIFT')
    api,*_ = api_components()
    require(api.__name__=='vllm.entrypoints.launchers.api_server.entry','HOST')
    runner=Path(importlib.util.find_spec('vllm_ascend').origin).parent/'worker/model_runner_v1.py'
    proof=check_source_contract(runner,CONTRACTS['stored_batch'])
    require(proof['admissible'] and proof['actual_sha256']==SOURCES['vllm_ascend/worker/model_runner_v1.py'],'C37')
    evidence=dict(installed=installed,source_manifest_sha256=sha(root/'candidate/source-manifest.json'),
        runner=proof,status='OFFLINE_OK',qualification_granted=False)
    (out/'installed.json').write_text(json.dumps(evidence,indent=2))
    print('OFFLINE_OK',len(installed))
if __name__=='__main__':main(Path(sys.argv[1]))
