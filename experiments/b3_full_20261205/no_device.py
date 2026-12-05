"""Check real installed candidate and 0.26 contracts without device access."""
import ctypes
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys


def run(root):
    root=Path(root);manifest=json.loads((root/'source-manifest.json').read_bytes())
    # Ascend's upstream Worker import queries hardware at module import time.
    # Verify its installation here; execute the real import in the mandatory
    # device-window preflight before loading the model (never mock the platform).
    import importlib.util
    assert importlib.util.find_spec('acl') is not None
    spec=importlib.util.find_spec('vllm_ascend')
    assert spec is not None and len(spec.submodule_search_locations)==1
    worker_path=Path(next(iter(spec.submodule_search_locations)))/'worker/worker.py'
    assert worker_path.is_file()
    inspected={}
    for name,sha in manifest.items():
        if not name.endswith('.py') or not name.startswith(('fault_injection/b3/','dcatpfi_tools/','src/')):continue
        module=name.removeprefix('src/').removesuffix('.py').replace('/','.')
        if module.endswith('.__init__'):module=module[:-9]
        loaded=importlib.import_module(module);path=Path(loaded.__file__).resolve()
        if str(root/'source') in str(path):raise ValueError('SOURCE_TREE_IMPORT_FORBIDDEN:'+module)
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=sha:raise ValueError('INSTALLED_SOURCE_SHA_MISMATCH:'+module)
        inspected[module]=dict(path=str(path),sha256=actual)
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.engine.protocol import ErrorResponse
    a=CompletionRequest(model='acceptance',prompt='hello',max_tokens=4,temperature=0,seed=42,request_id='contract')
    b=ChatCompletionRequest(model='acceptance',messages=[{'role':'user','content':'hello'}],max_tokens=4,request_id='contract')
    assert a.request_id==b.request_id=='contract'
    import fault_injection.b3.runtime as runtime
    from fault_injection.engines.native_regions import NativeRegions
    assert callable(runtime.Runtime) and callable(NativeRegions)
    import torch
    native=root/'native';native.mkdir(exist_ok=True)
    source=Path(importlib.import_module('fault_injection.b3').__file__).parent/'hccl_quant.cpp'
    cmd=['g++','-std=c++17','-O2','-fPIC','-shared','-DB3_QUANT_TEST_ONLY',str(source),'-o',str(native/'libb3_quant_cpu.so')]
    subprocess.run(cmd,check=True)
    library=ctypes.CDLL(str(native/'libb3_quant_cpu.so'))
    op=library.b3_quant_bf16;op.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_float)];op.restype=ctypes.c_int
    original=torch.tensor([-4.,-2.1,-1.9,0.,1.9,2.1,4.],dtype=torch.bfloat16);actual=original.clone()
    changed=ctypes.c_uint64();scale=ctypes.c_float()
    assert op(actual.data_ptr(),actual.numel(),ctypes.byref(changed),ctypes.byref(scale))==0
    expected=(original.float()/4).round().clamp(-1,1).mul(4).to(torch.bfloat16)
    assert torch.equal(actual,expected) and changed.value==int((actual!=original).sum()) and scale.value==4
    cann=Path('/usr/local/Ascend/cann')
    headers=list(cann.rglob('hccl.h'));acls=list(cann.rglob('acl.h'))
    hccl=next(p.parent.parent for p in headers if p.parent.name=='hccl')
    acl=next(p.parent.parent for p in acls if p.parent.name=='acl')
    subprocess.run(['g++','-std=c++17','-O2','-fPIC','-shared',str(source),'-I'+str(hccl),'-I'+str(acl),
        '-ldl','-pthread','-o',str(native/'libb3_hccl_quant.so')],check=True)
    result=dict(status='PASSED',source_manifest_sha256=hashlib.sha256((root/'source-manifest.json').read_bytes()).hexdigest(),
        installed=inspected,native={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in native.glob('*.so')},
        native_npu_verified=False,no_devices=True,actual_worker_import=False,
        actual_worker_import_required_in_a2_preflight=True,
        upstream_worker_sha256=hashlib.sha256(worker_path.read_bytes()).hexdigest())
    (root/'no-device.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='installed'}))


if __name__=='__main__':run(sys.argv[1])
