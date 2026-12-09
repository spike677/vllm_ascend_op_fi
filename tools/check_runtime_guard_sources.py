"""Installed-image source checks only: no model, NPU, group or live PASS."""
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from check_p1_source_guards import PATHS


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def main(candidate,output,profile):
    root=Path(candidate);manifest=json.loads((root/'source-manifest.json').read_bytes())
    distribution=importlib.metadata.distribution('dcatpfi-b3-candidate')
    installed={}
    for file in distribution.files:
        rel=str(file)
        if not rel.endswith('.py') or '.dist-info/' in rel:continue
        key=rel if rel in manifest else 'src/'+rel
        path=Path(distribution.locate_file(file)).resolve()
        assert key in manifest and root not in path.parents and sha(path)==manifest[key],key
        installed[key]=dict(path=str(path),sha256=sha(path))
    def resolve(relative):
        package,suffix=relative.split('/',1)
        spec=importlib.util.find_spec(package)
        if not spec:raise ValueError('PACKAGE_SOURCE_MISSING:'+package)
        roots=list(spec.submodule_search_locations or [])
        if not roots:raise ValueError('PACKAGE_SOURCE_ROOT_MISSING:'+package)
        matches=[Path(r)/suffix for r in roots if (Path(r)/suffix).is_file()]
        if len(matches)>1:raise ValueError('PACKAGE_SOURCE_AMBIGUOUS:'+relative)
        p=matches[0] if matches else Path(roots[0])/suffix
        if not p.is_file() and p.with_suffix('').is_dir():p=p.with_suffix('')/'__init__.py'
        return p
    from fault_injection.b3.stack import StackAdapter,SOURCES,ADDITIONAL_SOURCES
    from fault_injection.b3.reviewed_source_contracts import CONTRACTS
    from fault_injection.b3.reviewed_source_contracts_030 import CONTRACTS as NEW
    from fault_injection.b3.reviewed_runner_contracts import CONTRACTS as RUNNER
    from fault_injection.b3.source_contracts import check_source_contract
    adapter=StackAdapter();checks=[]
    keys=set(SOURCES)|set(ADDITIONAL_SOURCES)|set(CONTRACTS)|set(NEW)
    assert keys<=set(PATHS),keys-set(PATHS)
    locations={key:value[0] for key,value in PATHS.items()}
    if profile=='026':
        # Actual ca63 R1/native initialization source observations, not a
        # "matching SHA wins" search. New image paths are from V2 w05 facts.
        locations['quant.dynamic']='vllm_ascend/quantization/methods/w8a8_dynamic.py'
        locations['native.decoder']='vllm/model_executor/models/qwen3_next.py'
    assert profile in ('026','qwen4')
    for key in sorted(keys):
        path=resolve(locations[key])
        observation=adapter.check_source(key,path)
        checks.append(dict(key=key,relative_path=locations[key],observation=observation,
                           file_exists=path.is_file(),runtime_verified=False))
    provider=resolve('demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py')
    node=next(n for n in ast.parse(provider.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='audit_sources')
    pairs=next(n.value for n in node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='pairs' for t in n.targets))
    paths={'vocab_parallel_embedding':'vllm/model_executor/layers/vocab_parallel_embedding.py',
           'ascend':'vllm_ascend/ops/vocab_parallel_embedding.py','utils':'vllm/model_executor/layers/utils.py'}
    legacy=[]
    for pair in pairs.elts:
        module,expected=pair.elts;relative=paths[module.id];path=resolve(relative)
        actual=sha(path)
        legacy.append(dict(key='legacy.lm_head.'+module.id,path=str(path),expected=expected.value,actual=actual,
                           admissible=actual==expected.value,reason=None if actual==expected.value else 'LM_HEAD_SOURCE_CHANGED',
                           exception_type='ContextRefused',caught_per_recipe=True))
    runner_paths={'stored_batch':'vllm_ascend/worker/model_runner_v1.py',
        'prepared_batch':'vllm_ascend/worker/v2/model_runner.py',
        'prepared_batch_base':'vllm/v1/worker/gpu/model_runner.py',
        'runtime_guard_wrappers':'vllm_ascend/observability/runtime_guard/hooks.py',
        'eplb_wrapper':'vllm/v1/worker/gpu/eplb_utils.py'}
    runner=[dict(key=k,path=str(resolve(v)),source=check_source_contract(resolve(v),RUNNER[k]),
                 live_function_identity_verified=False) for k,v in runner_paths.items()]
    # Verify imported names used by device-only guards without importing framework
    # modules: missing exports remain blockers/unknown, never fabricated imports.
    def declares(relative,names):
        p=resolve(relative);declared=set()
        if p.is_file():
            for n in ast.parse(p.read_bytes()).body:
                if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):declared.add(n.name)
                elif isinstance(n,(ast.Import,ast.ImportFrom)):declared.update(a.asname or a.name.split('.')[0] for a in n.names)
                elif isinstance(n,(ast.Assign,ast.AnnAssign)):
                    for t in (n.targets if isinstance(n,ast.Assign) else [n.target]):
                        if isinstance(t,ast.Name):declared.add(t.id)
        return dict(path=str(p),sha256=sha(p),file_exists=p.is_file(),required=names,
                    missing=sorted(set(names)-declared),actual_import_executed=False)
    imports=[declares('vllm_ascend/sample/sampler.py',['random_sample','AscendSampler']),
             declares('vllm_ascend/device/device_op.py',['DeviceOperator','fused_gdn_gating_patch']),
             declares('vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py',['triton_split_qkv_rmsnorm_mrope']),
             declares('vllm/distributed/parallel_state.py',['get_tp_group'])]
    device_tree=ast.parse(resolve(locations['gdn.device']).read_bytes())
    cls=next(n for n in device_tree.body if isinstance(n,ast.ClassDef) and n.name=='BaseDeviceAdaptor')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='fused_gdn_gating')
    args=fn.args;names=[p.arg for p in args.args]
    signature_ok=(not args.posonlyargs and not args.kwonlyargs and args.vararg is None and args.kwarg is None and
        ((names==['A_log','a','b','dt_bias'] and not args.defaults) or
         (names==['A_log','a','b','dt_bias','output_head_major','output_raw_beta'] and len(args.defaults)==2 and
          all(isinstance(v,ast.Constant) and v.value is False for v in args.defaults) and
          all(isinstance(v.annotation,ast.Name) and v.annotation.id=='bool' for v in args.args[-2:]))))
    gdn_signature=dict(parameters=names,admissible=signature_ok,actual_call_flags_observed=False)
    ubatch=resolve('vllm/v1/worker/ubatching.py')
    from fault_injection.b3.tp_execution_policy import UBATCH_SHA
    tp_dependency=dict(path=str(ubatch),sha256=sha(ubatch),admissible=profile=='026' or sha(ubatch)==UBATCH_SHA,
        runtime_context_observed=False)
    sys.path[:0]=[str(root/'source/experiments/v11_20261206'),str(root/'source/experiments/b3_full_20261205')]
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_catalogue_device_guards','test_discovery_isolation','test_r1_path_restrictions',
        'test_contract_survey_server.ServerTests.test_routes_with_real_fastapi_annotation_resolution',
        'test_contract_survey_server.ServerTests.test_prebuilt_vllm_middleware_stack_and_streaming_rejection',
        'test_serving_routes.ServingRouteTests'])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(status='SOURCE_CHECKS_COMPLETE' if result.wasSuccessful() and not result.skipped else 'TEST_FAILED',
        source_manifest_sha256=sha(root/'source-manifest.json'),profile=profile,installed=installed,
        source_checks=checks,legacy_lm_head=legacy,runner_source_checks=runner,import_declarations=imports,
        gdn_signature=gdn_signature,tp_dependency=tp_dependency,
        tests=dict(total=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped)),
        model_loaded=False,devices=[],runtime_initialized=False,qualification_granted=False,
        limitation='Source identity/AST only. Live object binding, tensor geometry/layout, group, storage and recovery are not proved.')
    Path(output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],tests=report['tests'],sources=len(checks),legacy=[v['admissible'] for v in legacy])))
    raise SystemExit(report['status']=='TEST_FAILED')


if __name__=='__main__':main(*sys.argv[1:])
