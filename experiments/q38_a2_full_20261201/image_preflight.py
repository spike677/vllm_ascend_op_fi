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
        config=ModelConfig(model='/model',trust_remote_code=True,dtype='bfloat16',max_model_len=8192 if os.environ.get('DCAT_JOB_CASE')=='public_rope6' else 1024)
        cls,selected=ModelRegistry.resolve_model_cls(arch,config)
        return dict(architectures=arch,resolved=str(cls),selected=selected,config_sha256=hashlib.sha256(Path('/model/config.json').read_bytes()).hexdigest())
    check('real_model_class',model)
    def route():
        from fault_injection.product_contract import PRODUCT_CANDIDATES
        from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalSite
        assert '18.api_half' in PRODUCT_CANDIDATES
        return dict(public18=True,external_site=True,a3_qualification=False)
    check('routes',route)
    selected=os.environ.get('DCAT_JOB_CASE')
    if selected in ('full_text','cross_text','entry_text'):
        def native_sidecar():
            raw=Path('/source/native/dcat-native-build.json').read_bytes();metadata=json.loads(raw)
            expected='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'
            assert hashlib.sha256(raw).hexdigest()=='c61f1a27a78e27d65cb714f786a5f1015d64754550460027097ad0b04a973ea9'
            assert metadata['library_sha256']==expected==hashlib.sha256(Path('/source/native/libdcat_postwrite.so').read_bytes()).hexdigest()
            return dict(library_sha256=expected,build_metadata_sha256=hashlib.sha256(raw).hexdigest(),cann=metadata['cann'],qualification_granted=False)
        check('native_deployment_build_attestation',native_sidecar)
    for name in {'public_query28':['row28_product'],'public_rope6':['row6_product'],
                 'kv14':['kv_rows_product','kv_rows_provider'],'kv40':['kv_rows_product','kv_misdirect_provider'],
                 'collective38_native':['row38_native_product','fault_injection.sites.collective38_native'],
                 'missing_rank38_native':['missing_rank_native']}.get(selected,[]):
        check('integrated_route:'+name,lambda name=name:dict(file=importlib.import_module(name).__file__))
    if os.environ.get('DCAT_JOB_CASE','').startswith('public_'):
        check('public_full_recovery_observer',lambda:dict(
            trace_file=importlib.import_module('public_trace').__file__,
            observer=importlib.import_module('row38_product').RowsExtension.__qualname__))
    if os.environ.get('DCAT_JOB_CASE','').startswith('public_'):
        def token_id_api():
            from vllm.entrypoints.openai.completion.protocol import CompletionRequest
            req=CompletionRequest(model='acceptance',prompt='probe',max_tokens=4,logprobs=5,
                                  return_tokens_as_token_ids=True)
            assert req.model_dump()['return_tokens_as_token_ids'] is True
            if os.environ.get('DCAT_JOB_CASE')=='public_vision':
                from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
                from product_http_probe import visual_effect_payload
                image='data:image/png;base64,AA=='
                chat=ChatCompletionRequest(**visual_effect_payload('probe',image,
                    dict(temperature=0,seed=42,max_tokens=4,logprobs=5)))
                assert chat.model_dump()['return_tokens_as_token_ids'] is True
                assert chat.top_logprobs==5 and chat.logprobs is True
            return dict(return_tokens_as_token_ids=True,logprobs=5,model_loaded=False)
        check('effect_api_token_id_contract',token_id_api)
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
    if os.environ.get('DCAT_JOB_CASE') in ('wave_quant','public_quant31'):check('quant_routes',quant_routes)
    if os.environ.get('DCAT_JOB_CASE')=='public_quant31':
        def public31():
            from public_quant31 import MECHANISMS
            from fault_injection.product_contract import PRODUCT_CANDIDATES
            from fault_injection.quant_rows_contract import QuantRowsOptions
            assert all(m in PRODUCT_CANDIDATES for m in MECHANISMS)
            return [QuantRowsOptions(m).__dict__ for m in MECHANISMS]
        check('public31_trusted_option_routes',public31)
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
    if os.environ.get('DCAT_JOB_CASE')=='public_native':
        def native_product():
            from launcher import NATIVE_SHA
            library=Path('/native/libdcat_postwrite.so');receipt=Path('/native/receipt.json')
            if hashlib.sha256(library.read_bytes()).hexdigest()!=NATIVE_SHA:
                raise ValueError('PRODUCT_NATIVE_LIBRARY_HASH_MISMATCH')
            record=json.loads(receipt.read_bytes())
            if record.get('status')!='BUILD_AND_CPU_TESTS_ONLY' or record.get('library',{}).get('sha256')!=NATIVE_SHA:
                raise ValueError('PRODUCT_NATIVE_BUILD_RECEIPT_MISMATCH')
            for name,expected in record['sources'].items():
                actual=hashlib.sha256((source/'fault_injection/native_adapters/postwrite'/name).read_bytes()).hexdigest()
                if actual!=expected:raise ValueError('PRODUCT_NATIVE_BUILD_SOURCE_CHANGED:'+name)
            import ctypes
            lib=ctypes.CDLL(str(library))
            for name in ('dcat_pw_open_stream_v2','dcat_pw_copy_region_v2','dcat_pw_restore','dcat_pw_release'):
                getattr(lib,name)
            return dict(library_sha256=NATIVE_SHA,build_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
                        compiler=record['compiler'],sources=record['sources'],qualification_granted=False)
        check('reviewed_native_product_library',native_product)
    out=dict(status='PASSED' if not issues else 'REFUSED',issues=issues,checks=checks,model_loaded=False,hccl='SEPARATE_DEVICE_CHECK_REQUIRED')
    Path('/evidence/no-model-preflight.json').write_text(json.dumps(out,indent=2));print(json.dumps(out));return bool(issues)
if __name__=='__main__':raise SystemExit(main())
