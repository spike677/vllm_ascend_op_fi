"""Trusted A2 test initializer: no permit, no public authority-creating RPC."""
import hashlib,json,os,subprocess
from pathlib import Path


def enabled():return os.environ.get('DCAT_FORMAL_REGISTRY_SHA') is not None


def host_identity(worker):
    from fault_injection.environment import _live_soc
    soc,source=_live_soc()
    if source!='INITIALIZED_TORCH_NPU_DEVICE_QUERY' or soc['logical_device'] not in (0,1):
        raise ValueError('FORMAL_A2_LIVE_LOGICAL_DEVICE_REQUIRED')
    # The isolated container maps exactly /dev/davinci2 and /dev/davinci5.
    # Read both board identities live; never substitute a previous receipt.
    boards={};raw={}
    for card in (2,5):
        r=subprocess.run(['/usr/local/bin/npu-smi','info','-t','board','-i',str(card)],capture_output=True,timeout=15)
        r.check_returncode();text=r.stdout.decode()
        fields={line.split(':',1)[0].strip():line.split(':',1)[1].strip() for line in text.splitlines() if ':' in line}
        boards[card]={k:fields[k] for k in ('Software Version','Firmware Version','Product Name')}
        raw[str(card)]=hashlib.sha256(r.stdout+r.stderr).hexdigest()
    if boards[2]!=boards[5]:raise ValueError('FORMAL_A2_BOARD_IDENTITY_SPLIT')
    return dict(source='LIVE_TRUSTED_HOST_PROBE',rank=worker.rank,hardware_logical_device=soc['logical_device'],
        driver=boards[2]['Software Version'],firmware=boards[2]['Firmware Version'],
        observed_boards=boards,raw_sha256=raw)


def install(worker,authority):
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import install as install_registry
    return install_registry(worker,authority=authority,operator='product-acceptance',
        path='/source/formal/formal-registry.json',expected_sha256=os.environ['DCAT_FORMAL_REGISTRY_SHA'],observe_host=host_identity,
        native_paths=dict(postwrite='/source/native/libdcat_postwrite.so',hccl_quant='/source/native/libblue_hccl_quant.so',hccl_observe='/source/native/libhccl_observe.so'))


def audit(worker):
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import state
    from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import _BLUE
    s=state(worker)
    return dict(rank=worker.rank,permit_present=hasattr(worker,_BLUE),registry_sha256=s.sha256 if s else None,
        mode='PRODUCT_REGISTERED' if s else None)


def negatives(worker):
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import registered_for
    from demoncat.runtime.vllm_ascend.worker_extension.serving_context import ContextRefused
    result=[]
    for name in ('external.unregistered_formal_probe','33.paged_decode','34.matmul_fusion_proxy'):
        try:registered_for(worker,name)
        except ContextRefused as e:
            if str(e)!='PRODUCT_COMBINATION_NOT_REGISTERED':raise
            result.append(dict(mechanism=name,rejected=True,code=str(e)))
        else:raise ValueError('FORMAL_UNREGISTERED_NEGATIVE_NOT_REJECTED:'+name)
    return dict(**audit(worker),negatives=result)


def verify_installed_namespace():
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import implementation_identity
    document=json.loads(Path('/source/formal/formal-registry.json').read_bytes())
    current=implementation_identity()
    if current!=document['runtime_sha256']:raise ValueError('FORMAL_PRELOAD_RUNTIME_MISMATCH')
    return dict(status='FORMAL_NAMESPACE_AND_RUNTIME_VERIFIED_BEFORE_MODEL_LOAD',runtime_sha256=current)

if __name__=='__main__':print(json.dumps(verify_installed_namespace()))
