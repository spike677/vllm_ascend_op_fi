"""Target-image checks without loading a model; this never grants qualification."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path

def run(source,*,native_build=None):
    manifest=source/'source_manifest.json';records=json.loads(manifest.read_bytes());issues=[]
    for name,identity in records.items():
        p=source/name
        if not p.is_file() or p.stat().st_size!=identity['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=identity['sha256']:issues.append('SOURCE_IDENTITY:'+name)
    if issues:return dict(status='REFUSED',issues=issues,model_loaded=False,qualification_granted=False)
    for folder in ['','src','demo','experiments/worker_core_v11_20261118']:sys.path.insert(0,str(source/folder))
    import row38_product,kv_rows_product,row38_native_product
    from fault_injection.sites.collective38_native import NativeCollective38Site
    from demoncat.runtime.vllm_ascend.worker_extension.external_request_range import generation_limit
    from types import SimpleNamespace
    assert generation_limit(SimpleNamespace())==4
    assert generation_limit(SimpleNamespace(mechanism='external.row38_hccl_int8',stage='model',region_kind='transient',max_generation_tokens=16))==16
    # Import succeeds without devices. Actual runtime registration still needs
    # the complete observed model/Worker identity and a dedicated permit.
    assert NativeCollective38Site is not None
    native=None
    if native_build is not None:
        native=json.loads(native_build.read_bytes());library=native_build.parent/native['library']['file']
        if hashlib.sha256(library.read_bytes()).hexdigest()!=native['library']['sha256']:issues.append('NATIVE_LIBRARY_SHA')
        for name,record in native['dependencies'].items():
            p=Path(record['path'])
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:issues.append('NATIVE_RUNTIME_DEPENDENCY:'+name)
        if native['cann_root']!='/usr/local/Ascend/cann-9.1.0':issues.append('NATIVE_CANN_ROUTE')
    return dict(status='PASSED' if not issues else 'REFUSED',issues=issues,model_loaded=False,qualification_granted=False,
        source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),native_build=native,
        required_after_this=['ACTUAL_MODEL_SITE_AND_GROUP_CENSUS','TRUSTED_AUTHORITY_AND_FULL_DEPLOYMENT_IDENTITY','MISSING_PERMIT_NEGATIVE','MINIMAL_TWO_RANK_REAL_HCCL','TWO_OWNER_PRODUCT_ACCEPTANCE'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--native-build',type=Path);a=p.parse_args()
    result=run(a.source,native_build=a.native_build);print(json.dumps(result,indent=2));raise SystemExit(result['status']!='PASSED')
