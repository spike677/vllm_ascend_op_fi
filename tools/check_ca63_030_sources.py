"""Installed-ca63 source guards, without importing vLLM or accessing devices.

Source checks cannot manufacture a model census, live binding, or a passed
cross-environment experiment. Those unknowns remain separate in the output.
"""
import argparse
import ast
import collections
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path


PATHS = {
    'attention.backend': ('vllm_ascend/attention/attention_v1.py', ['C12','C16','C18','C19']),
    'rope.attention': ('vllm_ascend/patch/worker/patch_qwen3_5.py', ['C13','C14','C15']),
    'rope.kernel': ('vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py', ['C13','C14','C15']),
    'quant.dynamic': ('vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py', ['C04','C05','C06','C07','C32','C33','C34','C35']),
    'quant.prepared': ('vllm_ascend/quantization/prepared_linear_input.py', ['C06']),
    'native.decoder': ('vllm_ascend/patch/worker/patch_qwen3_5.py', ['C27','C29']),
    'native.norm': ('vllm_ascend/ops/layernorm.py', ['C28','C29']),
    'sampling.exponential': ('vllm_ascend/sample/sampler.py', ['C22']),
    'gdn.device': ('vllm_ascend/device/device_op.py', ['C03']),
    'gdn.kernel': ('vllm_ascend/ops/triton/fused_gdn_gating.py', ['C03']),
    'tp.parallel_state': ('vllm/distributed/parallel_state.py', ['C23']),
    'tp.communicator': ('vllm/distributed/device_communicators/base_device_communicator.py', ['C23','C24']),
    'mla.backend': ('vllm_ascend/attention/mla_v1.py', ['C31']),
    'mla.rotary': ('vllm_ascend/ops/rotary_embedding.py', ['C31']),
    'mla.model': ('vllm/model_executor/models/deepseek_v2.py', ['C31']),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def assignment(path, name):
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('ASSIGNMENT_NOT_FOUND:' + name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--r1-r2-keys', type=Path, required=True)
    args = parser.parse_args()
    from fault_injection.b3 import stack
    from fault_injection.b3.reviewed_source_contracts import CONTRACTS
    from fault_injection.b3.reviewed_source_contracts_030 import CONTRACTS as NEW
    from fault_injection.b3.entry_contract_catalog import REGISTRY
    root = Path(stack.__file__).resolve().parents[2]
    installed = importlib.metadata.distribution('dcatpfi-b3-candidate')
    framework = {name: importlib.metadata.distribution(name) for name in ('vllm','vllm-ascend')}
    def resolve(name):
        package, suffix = name.split('/', 1)
        spec = importlib.util.find_spec(package)
        base = Path(spec.origin).parent if spec and spec.origin else None
        path = base/suffix if base else Path(framework['vllm-ascend' if package=='vllm_ascend' else 'vllm'].locate_file(name))
        if not path.is_file() and path.suffix=='.py' and path.with_suffix('').is_dir():
            path=path.with_suffix('')/'__init__.py'
        return path.resolve()
    manifest = json.loads(args.manifest.read_bytes())
    assert digest(args.manifest) == '5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c'
    # The wheel contains the runtime subset; source/test files are separately
    # sealed in the source archive, never added to the import path here.
    checked = []
    for file in installed.files:
        rel = str(file)
        if not rel.endswith('.py') or '.dist-info/' in rel:
            continue
        path = Path(installed.locate_file(file)).resolve()
        key = rel if rel in manifest else 'src/'+rel
        assert key in manifest and digest(path)==manifest[key], ('INSTALLED_CANDIDATE_DRIFT',rel)
        checked.append(dict(path=rel, sha256=digest(path)))
    adapter = stack.StackAdapter()
    keys = set(stack.SOURCES) | set(stack.ADDITIONAL_SOURCES) | set(CONTRACTS) | set(NEW)
    assert keys <= set(PATHS), ('UNMAPPED_SOURCE_GUARD', keys-set(PATHS))
    rows=[]
    for key in sorted(keys):
        relative, cids = PATHS[key]
        observation = adapter.check_source(key, resolve(relative))
        status = ('MATCH' if observation['status']=='MATCH' else 'DRIFT_ACCEPTABLE' if observation['admissible']
                  else 'DRIFT_REJECTED' if observation['actual'] else 'SOURCE_MISSING')
        names = sorted({n for cid in cids for n in REGISTRY['contracts'][cid]['dependent_public_names']})
        rows.append(dict(key=key, relative_path=relative, verdict=status, contract_ids=cids,
            affected_names=names, observation=observation, runtime_verified=False))
    def declaration(relative, qualname, positional=None):
        path=resolve(relative)
        nodes=ast.parse(path.read_bytes()).body if path.is_file() else []
        node=None
        for name in qualname.split('.'):
            node=next((n for n in nodes if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name),None)
            if node is None:break
            nodes=getattr(node,'body',[])
        result=dict(path=str(path),source_sha256=digest(path),qualname=qualname,exists=node is not None,
            live_binding_verified=False)
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            result.update(arguments=ast.unparse(node.args),decorators=[ast.unparse(d) for d in node.decorator_list],line=node.lineno)
            if positional is not None:
                args=node.args
                plain=args.posonlyargs+args.args
                required=len(plain)-len(args.defaults)
                result['wrapper_positional_shape_compatible']=(required<=positional and
                    (positional<=len(plain) or args.vararg is not None) and
                    all(v is not None for v in args.kw_defaults))
        elif isinstance(node,ast.ClassDef):result['bases']=[ast.unparse(b) for b in node.bases]
        return result
    foundation_interfaces=[
        declaration('vllm_ascend/worker/model_runner_v1.py','NPUModelRunner.execute_model',2),
        declaration('vllm_ascend/worker/model_runner_v1.py','NPUModelRunner.sample_tokens'),
        declaration('vllm/model_executor/models/qwen3_5.py','Qwen3_5ForConditionalGeneration'),
        declaration('vllm/model_executor/models/qwen3_vl.py','Qwen3VLForConditionalGeneration.compute_logits',2),
        declaration('vllm/distributed/parallel_state.py','get_tp_group',0),
        declaration('vllm/distributed/parallel_state.py','GroupCoordinator')]
    import torch.distributed as dist
    distributed_interfaces={name:dict(callable=callable(getattr(dist,name,None)),
        signature=str(inspect.signature(getattr(dist,name))))
        for name in ('get_world_size','get_rank','all_gather_object')}
    used=json.loads(args.r1_r2_keys.read_bytes());assert len(used)==29
    by_key={r['key']:r for r in rows}
    per_name=[]
    for name,evidence in sorted(used.items()):
        checks=[dict(key=k,verdict=by_key[k]['verdict']) for k in evidence['source_keys']]
        per_name.append(dict(public_name=name,observed_026_source_checks=checks,
            source_scope='Actual ca63 R1/R2 initialization traces; 0.30 runtime may take additional branches',
            conditional_030_checks=[dict(key='quant.prepared',verdict=by_key['quant.prepared']['verdict'],
                condition='Only if PreparedLinearInput overlap path is declared/selected')]
                if 'quant.dynamic' in evidence['source_keys'] else [],
            global_optional_gdn_checks=[dict(key=k,verdict=by_key[k]['verdict']) for k in ('gdn.device','gdn.kernel')],
            gdn_note='Checked globally before recipe loop; only a real opaque GDN consumer makes this an obligation, not a blanket 29-name rejection.',
            rank_evidence=evidence['rank_evidence'],reference_bootstrap_sha256=evidence['bootstrap_sha256'],
            no_direct_source_guard=not checks,enabled=False,runtime_result='NOT_TESTED'))
    # These Engine guards are separate fixed-byte comparisons, NOT StackAdapter.
    legacy = root/'demoncat/runtime/vllm_ascend/worker_extension/persistent_kv_release.py'
    if not legacy.exists():
        legacy = Path(importlib.metadata.distribution('demoncatpfi').locate_file(
            'demoncat/runtime/vllm_ascend/worker_extension/persistent_kv_release.py')).resolve()
    expected = assignment(legacy,'SOURCE_SHA')
    engine=[]
    for key, relative in {'step':'vllm/v1/engine/core.py','free_request':'vllm/v1/core/sched/scheduler.py',
                           'free':'vllm/v1/core/kv_cache_manager.py'}.items():
        actual=digest(resolve(relative))
        engine.append(dict(key='engine.'+key,relative_path=relative,actual=actual,expected=expected[key],
            verdict='MATCH' if actual==expected[key] else 'DRIFT_REJECTED',contract_ids=['C17','C20'],
            gate='persistent_kv_release.verify_sources / v11_kv_release.verify_worker_sources',
            foundation_c36_same_gate=False))
    source_by_contract=collections.defaultdict(list)
    for row in rows:
        for cid in row['contract_ids']:source_by_contract[cid].append(row)
    capabilities=[]
    for name in sorted({r['public_name'] for r in REGISTRY['recipes'].values()}):
        definitions=[r for r in REGISTRY['recipes'].values() if r['public_name']==name]
        required=sorted({c for r in definitions for c in r['required_contract_ids']})
        rejected=sorted({r['key'] for c in required for r in source_by_contract[c]
                         if r['verdict'] in ('DRIFT_REJECTED','SOURCE_MISSING')})
        capabilities.append(dict(public_name=name,required_contract_ids=required,
            associated_source_rejections=rejected,
            status='NOT_LIVE_VERIFIED',enabled=False,
            note='Association is not proof every guard executes for this recipe; no model or runtime group loaded.'))
    result=dict(schema='dcat.ca63-030-source-preflight.v1',candidate='ca63',
        source_manifest_sha256=digest(args.manifest),installed_candidate_version=installed.version,
        installed_root=str(root),installed_python_files=checked,
        software={n:d.version for n,d in framework.items()},
        reviewed_026_keys=sorted(CONTRACTS),reviewed_030_keys=sorted(NEW),
        stack_checks=rows,stack_counts=dict(collections.Counter(r['verdict'] for r in rows)),
        foundation_interfaces=foundation_interfaces,torch_distributed_interfaces=distributed_interfaces,
        r1_r2_per_name_source_checks=per_name,r1_r2_reference_sha256=digest(args.r1_r2_keys),
        separate_engine_fixed_byte_checks=engine,capabilities=capabilities,
        foundation_verdict='RUNTIME_PROTOCOL_NOT_TESTED',
        foundation_note='Readonly C23 survey requires admissible tp.parallel_state. Foundation.prepare uses live protocol/identity evidence; audit its separate path before claiming all 65 are refused.',
        vocabulary_note='No StackAdapter lm.vocab key: vocabulary_contract reviews actual N-rank shard metadata; not provable without a loaded model.',
        device_access=False,injection_performed=False,live_bindings_granted=False,
        cross_environment_verified_public_names=0,
        cross_environment_contract_counts={'direct_reuse':0,'modified_verified':0,'unavailable_verified':0,
            'development_required_verified':0,'not_live_verified':38})
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(stack_counts=result['stack_counts'],reviewed_030_keys=sorted(NEW),
        public_names=len(capabilities),output=str(args.output))))


if __name__ == '__main__':
    main()
