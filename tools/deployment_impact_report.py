"""Read-only comparison of recorded deployment facts; never an admission check.

Missing facts remain unknown, including when both sides omit them. No imports
from candidate code, network access, model loading, binding, or repair occur.
"""
import argparse
import hashlib
import json
from pathlib import Path


# These paths select recorded facts, not alternative semantic implementations.
# A version alone does not prove that installed source/schema/ABI is unchanged.
FIELDS = {
    'model_structure': ('model_class', 'model_config_sha256', 'module_structure_sha256'),
    'quant_scheme': ('quantization_config_sha256', 'actual_quant_methods_sha256'),
    'runtime_source': ('software.vllm', 'software.vllm-ascend', 'runtime_source_manifest_sha256'),
    'torch_npu_schema': ('software.torch', 'software.torch-npu', 'operator_schema_manifest_sha256'),
    'cann_acl': ('cann_version', 'driver_version', 'cann_binary_manifest_sha256'),
    'native_abi': ('native_library_manifest_sha256', 'native_abi_observation_sha256'),
    'hardware': ('hardware.soc', 'hardware.sku', 'hardware.firmware'),
    'topology': ('topology.tp', 'topology.ep', 'topology.pp', 'topology.cp'),
    'exec_mode': ('launch.enforce_eager', 'launch.compilation_config',
                  'launch.enable_chunked_prefill', 'launch.max_num_seqs',
                  'launch.max_num_batched_tokens', 'launch.plugins'),
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def fact_at(identity, path):
    value = identity
    for key in path.split('.'):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if (value is None or value == '' or (isinstance(value, dict) and not value)
            or isinstance(value, str) and value.lower() in
            ('unknown', 'not_observed', 'pending', 'unproven')):
        return None
    return value


def compare(left, right, catalog):
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError('DEPLOYMENT_IDENTITY_OBJECT_REQUIRED')
    dimensions = {}
    for dimension, paths in FIELDS.items():
        fields, changed, unknown = [], [], []
        for path in paths:
            a, b = fact_at(left, path), fact_at(right, path)
            status = ('UNKNOWN' if a is None or b is None else
                      'SAME_RECORDED_FACT' if canonical(a) == canonical(b) else 'CHANGED')
            if status == 'CHANGED':
                changed.append(path)
            elif status == 'UNKNOWN':
                unknown.append(path)
            fields.append(dict(path=path, status=status,
                left_sha256=None if a is None else digest(a),
                right_sha256=None if b is None else digest(b)))
        status = ('CHANGED_WITH_GAPS' if changed and unknown else 'CHANGED' if changed else
                  'INSUFFICIENT_EVIDENCE' if unknown else 'SAME_RECORDED_FACTS')
        dimensions[dimension] = dict(status=status, changed_fields=changed,
                                     unknown_fields=unknown, fields=fields)
    # Whole-image/product/model-artifact changes are also reported. They are
    # not silently interpreted as changes in a particular semantic dimension.
    outer = {}
    for key in ('image_digest', 'source_manifest_sha256', 'model_artifact_manifest_sha256'):
        a, b = fact_at(left, key), fact_at(right, key)
        outer[key] = ('UNKNOWN' if a is None or b is None else
                      'SAME_RECORDED_FACT' if canonical(a) == canonical(b) else 'CHANGED')
    contracts = {c['id']: c for c in catalog['contracts']}
    if len(contracts) != len(catalog['contracts']):
        raise ValueError('DUPLICATE_CONTRACT_ID')
    direct = {}
    for cid, contract in contracts.items():
        deps = contract.get('depends_on')
        evidence = contract.get('depends_on_evidence', {})
        if (not isinstance(deps, list) or not deps or len(deps) != len(set(deps))
                or not set(deps) <= set(FIELDS) or set(evidence) != set(deps)
                or any(not evidence[d] for d in deps)):
            raise ValueError('REVIEWED_DEPENDENCY_LABELS_REQUIRED:' + cid)
        changed = [d for d in deps if dimensions[d]['changed_fields']]
        unknown = [d for d in deps if dimensions[d]['unknown_fields']]
        direct[cid] = dict(changed_dimensions=changed, unknown_dimensions=unknown,
                           dependency_impacts=[], public_names=[])
    # Propagate documented contract dependencies to a fixed point, with cycle
    # protection. This predicts review scope; no propagation grants a binding.
    dependencies = {cid: set(c.get('dependency_ids', [])) for cid, c in contracts.items()}
    for cid, deps in catalog.get('contract_dependencies', {}).items():
        if cid not in contracts:
            raise ValueError('UNKNOWN_DEPENDENT_CONTRACT:' + cid)
        dependencies[cid].update(deps)
    if any(not deps <= set(contracts) for deps in dependencies.values()):
        raise ValueError('UNKNOWN_CONTRACT_DEPENDENCY')
    impacted = {cid for cid, r in direct.items() if r['changed_dimensions'] or r['unknown_dimensions']}
    while True:
        new = impacted | {cid for cid, deps in dependencies.items() if deps & impacted}
        if new == impacted:
            break
        impacted = new
    foundation = set(catalog.get('foundation', {}).get('mandatory_contract_ids', []))
    if not foundation <= set(contracts):
        raise ValueError('UNKNOWN_FOUNDATION_CONTRACT')
    names, conditional = {}, {}
    for recipe in catalog['recipes']:
        deps = set(recipe['required_contract_ids']) | foundation
        if not deps <= set(contracts):
            raise ValueError('UNKNOWN_RECIPE_CONTRACT')
        name = recipe['public_name']
        names.setdefault(name, set()).update(deps & impacted)
        branch_ids = {cid for branch in recipe.get('branch_contracts', []) for cid in branch['contract_ids']}
        if not branch_ids <= set(contracts):
            raise ValueError('UNKNOWN_BRANCH_CONTRACT')
        conditional.setdefault(name, set()).update(branch_ids & impacted)
    for cid, result in direct.items():
        result['dependency_impacts'] = sorted(dependencies[cid] & impacted)
        result['public_names'] = sorted(n for n, deps in names.items() if cid in deps)
        result['review_required'] = cid in impacted
    return dict(schema='dcat.deployment-impact-report.v1',
        purpose='REVIEW_SCOPE_PREDICTION_ONLY', admission_decision=None,
        compatibility_decision=None, recovery_decision=None,
        dimensions=dimensions, identity_changes=outer, contracts=direct,
        affected_public_names={n: sorted(deps) for n, deps in sorted(names.items()) if deps},
        conditional_public_names={n: sorted(deps) for n, deps in sorted(conditional.items()) if deps},
        additional_review_required=any(v != 'SAME_RECORDED_FACT' for v in outer.values()),
        qualification_granted=False, reuse_classification='PENDING_ONSITE_REVIEW',
        human_work_seconds=None)


def select(value, pointer):
    if not pointer:
        return value
    if not pointer.startswith('/'):
        raise ValueError('JSON_POINTER_REQUIRED')
    for part in pointer[1:].split('/'):
        key = part.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('DUPLICATE_JSON_KEY:' + key)
            result[key] = value
        return result
    return json.loads(path.read_bytes(), object_pairs_hook=unique,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError('NONFINITE_JSON:' + x)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--left-at', default='')
    parser.add_argument('--right-at', default='')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inputs = (args.left, args.right, args.catalog)
    if args.output.resolve() in {p.resolve() for p in inputs}:
        raise ValueError('OUTPUT_MUST_NOT_OVERWRITE_INPUT')
    report = compare(select(read_json(args.left), args.left_at),
                     select(read_json(args.right), args.right_at), read_json(args.catalog))
    report['inputs'] = {key: dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                        for key, path in zip(('left', 'right', 'catalog'), inputs)}
    report['selectors'] = dict(left=args.left_at, right=args.right_at)
    # Exclusive creation keeps the previous prediction available for comparison
    # with later onsite evidence. No absolute input paths or identity values leak.
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(report=str(args.output), affected_names=len(report['affected_public_names']),
                         admission_decision=None)))


if __name__ == '__main__':
    main()
