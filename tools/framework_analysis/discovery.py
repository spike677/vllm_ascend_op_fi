"""Architecture inventory from sealed registries, preserving activation gaps."""
import ast
from collections import Counter
from p3_static_registry import upstream_registry, ascend_overrides, walk_statements


STAGES = ('discovered', 'implementation_resolved', 'ascend_registered',
          'components_extracted', 'fault_mappable', 'device_validated')


def registrations(source, module):
    """Additional literal AutoModel/AutoConfig/plugin registrations; never import."""
    data = source.load(module)
    if data is None:return [], [dict(module=module, reason='REGISTRATION_SOURCE_MISSING')]
    rows = []; unresolved = []
    for node, conditions, scope in walk_statements(data['tree'].body):
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):continue
        call = node.value
        if not isinstance(call.func, ast.Attribute) or call.func.attr not in ('register_model', 'register'):continue
        owner = ast.unparse(call.func.value)
        row = dict(api=owner + '.' + call.func.attr, conditions=list(conditions),
                   activation=list(scope), path=data['path'], sha256=data['sha256'], line=node.lineno,
                   arguments=[ast.unparse(x) for x in call.args])
        if call.func.attr == 'register_model' and len(call.args) == 2 and all(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in call.args):
            row.update(architecture=call.args[0].value, implementation=call.args[1].value)
            rows.append(row)
        elif call.func.attr == 'register' and ('AutoModel' in owner or 'AutoConfig' in owner):
            row['reason'] = 'AUTO_REGISTRY_CLASS_OR_CONFIG_JOIN_REQUIRED'
            unresolved.append(row)
        else:
            row['reason'] = 'DYNAMIC_REGISTRATION_NOT_EXECUTED'
            unresolved.append(row)
    return rows, unresolved


def discover(source, *, cached_patches=(), additional_modules=(), configs=()):
    upstream = source.load('vllm.model_executor.models.registry')
    if upstream is None:raise ValueError('UPSTREAM_REGISTRY_NOT_CAPTURED')
    base = upstream_registry(ast.unparse(upstream['tree']))
    ascend = source.load('vllm_ascend.models')
    overrides, gaps = ascend_overrides(ast.unparse(ascend['tree'])) if ascend else ([], [dict(reason='ASCEND_REGISTRY_NOT_CAPTURED')])
    # Original AST text is necessary for source line numbers.
    if ascend:
        overrides, gaps = ascend_overrides((source.root / ascend['path']).read_text(encoding='utf8'))
        for r in overrides:r.update(path=ascend['path'], sha256=ascend['sha256'], origin='ascend')
    extra = []
    for module in additional_modules:
        entries, unresolved = registrations(source, module)
        extra.extend(dict(e, origin='external') for e in entries); gaps.extend(unresolved)
    remote = []
    for config in configs:
        for api, target in config.get('auto_map', {}).items():
            remote.append(dict(api=api, implementation=target, status='REMOTE_CODE_NOT_EXECUTED',
                               architecture=config.get('architectures', [])))
    by_arch = {name: [dict(implementation=target, origin='upstream', conditions=[], activation=[],
                          path=upstream['path'], sha256=upstream['sha256'])] for name,target in base.items()}
    for row in overrides + extra:by_arch.setdefault(row['architecture'], []).append(row)
    rows = []
    for architecture, candidates in sorted(by_arch.items()):
        resolved = []
        for candidate in candidates:
            target = candidate['implementation']
            resolved.append(dict(candidate, resolution=source.resolve(target)))
        # A declaration inside a registration function is not proof it ran.
        uncertain = len(resolved) > 1 or any(r.get('conditions') or r.get('activation') for r in resolved)
        exact = len(resolved) == 1 and resolved[0]['resolution']['status'] == 'RESOLVED_SOURCE' and not uncertain
        stages = {key:False for key in STAGES}
        stages.update(discovered=True, implementation_resolved=exact,
                      ascend_registered=any(r['origin']=='ascend' for r in resolved))
        rows.append(dict(architecture=architecture, candidates=resolved,
                         final_implementation=resolved[0]['resolution'] if exact else None,
                         resolution_status='RESOLVED_SOURCE' if exact else 'PARTIAL_OR_RUNTIME_ACTIVATION_REQUIRED',
                         stages=stages, qualification_granted=False))
    # Reuse the already extracted patch inventory; recheck only its listed files.
    patches = []
    for packet in cached_patches:
        module = packet['path'].removesuffix('.py').replace('/', '.')
        if module.endswith('.__init__'):module=module[:-9]
        data=source.load(module)
        if data is None or data['sha256'] != packet['sha256']:raise ValueError('PATCH_SOURCE_CHANGED')
        patches.append(packet)
    return dict(schema='dcat.architecture-discovery.v2', architectures=rows,
        patches=patches, unresolved_registrations=gaps, remote_code=remote,
        external_inventory_status='ONLY_EXPLICIT_ARCHIVED_MODULES; PLUGIN_ENTRY_POINTS_NOT_CAPTURED',
        counts=dict(Counter(r['resolution_status'] for r in rows)),
        source_files=dict(source.used), source_only=True, models_loaded=False,
        qualification_granted=False)
