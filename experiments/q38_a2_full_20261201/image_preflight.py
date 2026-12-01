"""Collect all no-model checks before the separate HCCL device check."""
import hashlib,importlib,json,os,sys
from pathlib import Path

def main():
    source=Path('/source');issues=[];checks={}
    def check(name,fn):
        try:checks[name]=fn()
        except Exception as e:issues.append(dict(check=name,error=repr(e)))
    def identity():
        rows=json.loads((source/'source_manifest.json').read_bytes())
        bad=[n for n,r in rows.items() if hashlib.sha256((source/n).read_bytes()).hexdigest()!=r['sha256']]
        if bad:raise ValueError('SOURCE_MISMATCH:'+repr(bad))
        return dict(files=len(rows),sha256=hashlib.sha256((source/'source_manifest.json').read_bytes()).hexdigest())
    check('source',identity)
    for name in ('torch','torch_npu','vllm','vllm_ascend','fault_injection.product_contract','demoncat.runtime.vllm_ascend.worker_extension.product_host','row38_product','product_http_probe','tools.product_effect_probe','dcatpfi_tools.registry'):
        check(name,lambda name=name:dict(file=getattr(importlib.import_module(name),'__file__',None)))
    def model():
        c=json.loads(Path('/model/config.json').read_bytes())
        arch=c['architectures'];assert arch
        from vllm.model_executor.models.registry import ModelRegistry
        from vllm.config import ModelConfig
        config=ModelConfig(model='/model',trust_remote_code=True,dtype='bfloat16',max_model_len=1024)
        cls,selected=ModelRegistry.resolve_model_cls(arch,config)
        return dict(architectures=arch,resolved=str(cls),selected=selected,config_sha256=hashlib.sha256(Path('/model/config.json').read_bytes()).hexdigest())
    check('real_model_class',model)
    def route():
        from fault_injection.product_contract import PRODUCT_CANDIDATES
        from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalSite
        assert '18.api_half' in PRODUCT_CANDIDATES
        return dict(public18=True,external_site=True,a3_qualification=False)
    check('routes',route)
    def quant_routes():
        import torch_npu
        from fault_injection.sites.quant_call import SOURCE_SHA
        from vllm_ascend.quantization.methods.w8a8_dynamic import AscendW8A8DynamicLinearMethod
        import inspect
        path=Path(inspect.getsourcefile(AscendW8A8DynamicLinearMethod));sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if sha!=SOURCE_SHA:raise ValueError('QUANT_SCHEME_SOURCE_CHANGED:'+sha)
        import torch
        schema=torch.ops.npu.npu_quant_matmul.default._schema
        if [a.name for a in schema.arguments][:3]!=['x1','x2','scale']:raise ValueError('QMM_PARAMETER_SCHEMA_CHANGED:'+str(schema))
        return dict(source=str(path),sha256=sha,dynamic_quant_schema=str(torch_npu.npu_dynamic_quant),qmm_schema=str(schema))
    # Every new job validates its own real import/source routes, even before weights load.
    if os.environ.get('DCAT_JOB_CASE')=='wave_quant':check('quant_routes',quant_routes)
    if os.environ.get('DCAT_JOB_CASE')=='wave_persistent12':
        check('lm_head_source_audit',lambda:importlib.import_module('lm_head_provider').audit_sources())
    if os.environ.get('DCAT_JOB_CASE') in ('wave_persistent21','wave_persistent2_requant','wave_persistent2_xor'):
        check('persistent_quant_routes',quant_routes)
        check('persistent_factory',lambda:str(importlib.import_module('parameter_provider').Row21Provider))
        check('persistent_body_factory',lambda:str(importlib.import_module('weight_body_provider').WeightBodyProvider))
    if os.environ.get('DCAT_JOB_CASE') in ('wave_quant','wave_vision','wave_reverse','wave_module','wave_outputs','wave_visual_more','wave_conv20','wave_sampling'):
        def wave_routes():
            from wave_quant import variants
            from fault_injection.sites.conv_precision import ConvPrecisionSite
            from fault_injection.sites.reverse_matmul import ReverseMatmulSite
            return [dict(variant=name,stage=stage,factory=factory.__qualname__) for name,factory,stage in variants()]
        check('wave_import_and_stage_routes',wave_routes)
    def native():
        import ctypes
        lib=ctypes.CDLL('libascendcl.so')
        for path in ('/usr/local/Ascend/cann/ascend_toolkit_install.info','/usr/local/Ascend/cann/aarch64-linux/ascend_toolkit_install.info','/usr/local/Ascend/cann/version.cfg'):
            if Path(path).exists():return dict(acl_loaded=True,metadata_path=path,metadata=Path(path).read_text())
        raise ValueError('CANN_METADATA_NOT_FOUND')
    check('native_runtime',native)
    out=dict(status='PASSED' if not issues else 'REFUSED',issues=issues,checks=checks,model_loaded=False,hccl='SEPARATE_DEVICE_CHECK_REQUIRED')
    Path('/evidence/no-model-preflight.json').write_text(json.dumps(out,indent=2));print(json.dumps(out));return bool(issues)
if __name__=='__main__':raise SystemExit(main())
