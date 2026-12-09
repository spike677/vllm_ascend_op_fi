"""Inventory admission guards, including legacy guards outside C01-C38.

Static candidates are not claims that a branch executed on a device.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
# Boundary review applies to these functions when called from Runtime.__init__.
# Later calls (install/bind/enable) are explicitly retained as separate obligations.
PER_RECIPE={
 'attention.py:validate', 'communication.py:actual', 'mla_admission.py:validate_recipe',
 'mla_rope.py:validate', 'native.py:validate_residual_sources', 'native.py:configuration',
 'quant.py:validate_pairs', 'prepared_runtime.py:declared_prepared_type',
 'rope.py:validate', 'sampling.py:validate', 'weights.py:prepare_metadata',
 'weights.py:vocabulary_rows', 'vision.py:validate', 'runtime.py:_describe',
}
SHARED={'environment_runtime.py:initialize','environment_runtime.py:evaluate',
 'runner_adapters.py:select_adapter','runner_source_contracts.py:verify_runner',
 'runner_source_contracts.py:verified_chain','foundation_protocol.py:__init__',
 'foundation_binding.py:source_snapshot','stack.py:binding_observation',
 'runtime.py:__init__','runtime.py:_source_sha','quant.py:validated_sites'}
LATER={'kv_cache_identity.py:describe','parameter_storage_probe.py:layout',
 'parameter_storage_probe.py:private_roundtrip','rope_contracts.py:validate_parent',
 'sampling_contracts.py:original_function','runtime.py:fence','runtime.py:_activate_kv',
 'storage.py:__init__','weights.py:activate'}


def boundary(path, fn):
    key=Path(path).name+':'+fn
    if key in PER_RECIPE:
        return dict(stage='recipe_initialization',caught=['ValueError','ContextRefused'],
                    escaping=['ImportError','AttributeError','TypeError','OSError','RuntimeError (except ContextRefused)'],
                    note='Explicit refusals are local; imports, reflection and file reads can still escape. Revalidation outside the loop is not covered.')
    if key=='opaque_consumers.py:validated_reader':
        return dict(stage='shared_optional_probe',caught=['ValueError','ImportError','AttributeError'],
                    escaping=['TypeError','OSError','RuntimeError'],note='Recorded as opaque_probe_error in the initial probe; install calls it again outside this catch.')
    if key in SHARED:return dict(stage='shared_initialization',caught=[],escaping=['All exceptions at this boundary'],note='Shared failures abort initialization; do not convert to per-recipe success.')
    if key in LATER:return dict(stage='later_binding_or_execution',caught=[],escaping=['Caller-dependent'],note='Not a source-only Runtime catalogue check; retained for impact visibility.')
    if '/qwen38/' in path:
        if Path(path).name=='lm_head_provider.py' and fn=='audit_sources':
            return dict(stage='legacy_recipe_initialization',caught=['ContextRefused'],escaping=['ImportError','TypeError','OSError'],note='Actual B3 vocabulary_zero caller; fixed source SHA retained.')
        return dict(stage='legacy_provider_not_called_by_b3_catalogue',caught=[],escaping=['Caller-dependent'],note='Historical provider path; not treated as an executed B3 check.')
    return dict(stage='static_candidate_requires_caller_review',caught=[],escaping=['Unresolved'],note='Not silently considered safe or covered.')


def inventory():
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]
    from fault_injection.b3.entry_contract_catalog import REGISTRY
    from fault_injection.b3.recipes import RECIPES
    names=sorted({r['public_name'] for r in REGISTRY['recipes'].values()})
    vocab=sorted({REGISTRY['recipes'][n]['public_name'] for n,r in RECIPES.items() if r['handler']=='vocabulary_zero'})
    rows=[]; source_files={}
    paths=list((ROOT/'fault_injection/b3').glob('*.py'))
    paths+=list((ROOT/'src/demoncat/runtime/vllm_ascend/worker_extension/qwen38').glob('*.py'))
    for p in sorted(paths):
        raw=p.read_bytes(); tree=ast.parse(raw); relative=p.relative_to(ROOT).as_posix()
        source_files[relative]=hashlib.sha256(raw).hexdigest()
        for fn in ast.walk(tree):
            if not isinstance(fn,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
            device=[]; checks=[]; raises=[]; hashes=[]
            for n in ast.walk(fn):
                if isinstance(n,ast.Compare) and ('device.type' in ast.unparse(n) or 'model_device' in ast.unparse(n)):
                    device.append(dict(line=n.lineno,expression=ast.unparse(n)))
                if isinstance(n,ast.Call) and any(k in ast.unparse(n.func) for k in (
                    'source_matches','audit_sources','check_source','verify_runner','binding_observation','sha256')):
                    checks.append(dict(line=n.lineno,expression=ast.unparse(n)))
                if isinstance(n,ast.Raise) and n.exc is not None:raises.append(ast.unparse(n.exc))
                if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)==64 and all(c in '0123456789abcdef' for c in n.value):hashes.append(n.value)
            if not (device or checks or hashes):continue
            row=dict(id=relative+':'+fn.name+':'+str(fn.lineno),path=relative,function=fn.name,line=fn.lineno,
                     device_conditions=device,source_checks=checks,hardcoded_sha256=sorted(set(hashes)),
                     explicit_raises=sorted(set(raises)),boundary=boundary(relative,fn.name))
            row['dependent_public_names']=vocab if p.name=='lm_head_provider.py' and fn.name=='audit_sources' else names
            row['impact_basis']='direct vocabulary_zero caller' if row['dependent_public_names']==vocab else 'conservative dependency envelope; caller review required before narrowing'
            rows.append(row)
    return dict(schema='dcat.runtime-guard-inventory.v1',product_files=source_files,guards=rows,
                simulated=False,qualification_granted=False,
                scope='All device comparisons/source-check candidates in b3 and legacy qwen38; boundary classification distinguishes initialization from later or unrelated paths.')


if __name__=='__main__':
    value=inventory(); out=DOCS/'runtime-guard-inventory-20261209.json'
    out.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(guards=len(value['guards']),device_branches=sum(len(g['device_conditions']) for g in value['guards']))))
