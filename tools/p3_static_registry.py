"""S1: parse installed registries/patch declarations without importing models."""
import ast
import hashlib
import json
import os
from pathlib import Path
from prepare_p3_static_sources import SOURCE
from generate_p3_framework_read_rules import DOC, IMAGES


def literal(node, values):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in values:
        return values[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        parts = [literal(x, values) for x in node.elts]
        return tuple(parts) if isinstance(node, ast.Tuple) else parts
    if isinstance(node, ast.Dict):
        result = {}
        for key, value in zip(node.keys, node.values):
            if key is None:
                result.update(literal(value, values))
            else:
                result[literal(key, values)] = literal(value, values)
        return result
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return literal(node.left, values) | literal(node.right, values)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'items' and not node.args and not node.keywords:
        value = literal(node.func.value, values)
        if type(value) is dict:
            return list(value.items())
    if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1:
        left, right = literal(node.left, values), literal(node.comparators[0], values)
        if isinstance(node.ops[0], ast.Eq):return left == right
        if isinstance(node.ops[0], ast.In):return left in right
    if isinstance(node, ast.DictComp) and len(node.generators) == 1:
        generator = node.generators[0]
        if generator.is_async:
            raise ValueError('STATIC_ASYNC_COMPREHENSION')
        result = {}
        for value in literal(generator.iter, values):
            bound = dict(values)
            def bind(target, item):
                if isinstance(target, ast.Name):bound[target.id] = item
                elif isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == len(item):
                    for sub, part in zip(target.elts, item):bind(sub, part)
                else:raise ValueError('STATIC_COMPREHENSION_BINDING')
            bind(generator.target, value)
            if all(literal(test, bound) for test in generator.ifs):
                result[literal(node.key, bound)] = literal(node.value, bound)
        return result
    raise ValueError('STATIC_EXPRESSION_UNRESOLVED:' + ast.unparse(node))


def upstream_registry(text):
    values = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = literal(node.value, values)
            except ValueError:
                pass
    result = values.get('_VLLM_MODELS')
    if not isinstance(result, dict) or not result:
        raise ValueError('STATIC_MODEL_REGISTRY_UNRESOLVED')
    for name, pair in result.items():
        if not isinstance(name, str) or not isinstance(pair, tuple) or len(pair) != 2 or not all(isinstance(v, str) for v in pair):
            raise ValueError('STATIC_MODEL_REGISTRY_ENTRY:' + str(name))
    return {name: (module if module.startswith('vllm.') else 'vllm.model_executor.models.' + module) + ':' + cls
            for name, (module, cls) in result.items()}


def walk_statements(nodes, conditions=(), scope=()):
    for node in nodes:
        yield node, conditions, scope
        if isinstance(node, ast.If):
            yield from walk_statements(node.body, conditions + (ast.unparse(node.test),), scope)
            yield from walk_statements(node.orelse, conditions + ('not (' + ast.unparse(node.test) + ')',), scope)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield from walk_statements(node.body, conditions, scope + (node.name,))
        elif isinstance(node, (ast.For, ast.While, ast.With, ast.AsyncWith)):
            yield from walk_statements(node.body, conditions + (ast.unparse(node).splitlines()[0],), scope)
            yield from walk_statements(getattr(node, 'orelse', []), conditions, scope)
        elif isinstance(node, ast.Try):
            yield from walk_statements(node.body, conditions + ('imports/try body succeeds',), scope)
            for handler in node.handlers:
                yield from walk_statements(handler.body, conditions + ('except ' + (ast.unparse(handler.type) if handler.type else '*'),), scope)
            yield from walk_statements(node.orelse + node.finalbody, conditions, scope)


def ascend_overrides(text):
    entries = []
    unresolved = []
    for node, conditions, scope in walk_statements(ast.parse(text).body):
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if ast.unparse(call.func) != 'ModelRegistry.register_model':
            continue
        try:
            name, target = [literal(a, {}) for a in call.args]
            assert isinstance(name, str) and isinstance(target, str) and ':' in target
        except (ValueError, AssertionError):
            unresolved.append(dict(line=node.lineno, expression=ast.unparse(node)))
            continue
        entries.append(dict(architecture=name, implementation=target, conditions=list(conditions),
                            activation=list(scope), line=node.lineno))
    return entries, unresolved


def qualify(node, imports):
    value = ast.unparse(node)
    first, dot, tail = value.partition('.')
    return imports.get(first, first) + (dot + tail if dot else '')


def patch_declarations(text, module):
    imports = {}
    rows = []
    for node, conditions, scope in walk_statements(ast.parse(text).body):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                imports[alias.asname or alias.name] = node.module + '.' + alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.asname or alias.name.split('.')[0]] = alias.name if alias.asname else alias.name.split('.')[0]
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and isinstance(node.value, (ast.Name, ast.Attribute)) and not scope:
                    imports[target.id] = qualify(node.value, imports)
                if isinstance(target, ast.Attribute):
                    name = qualify(target, imports)
                    if name.startswith(('vllm.', 'vllm_ascend.')):
                        rows.append(dict(kind='attribute_assignment', target=name,
                            replacement=qualify(node.value, imports), line=node.lineno,
                            conditions=list(conditions), activation=list(scope)))
                if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                        and target.value.id == 'REGISTERED_ASCEND_OPS'
                        and isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str)):
                    rows.append(dict(kind='custom_op_subscript_override', target=target.slice.value,
                        replacement=qualify(node.value, imports), line=node.lineno,
                        conditions=list(conditions), activation=list(scope)))
                if isinstance(target, ast.Name) and target.id == 'REGISTERED_ASCEND_OPS' and isinstance(node.value, ast.Dict):
                    for key, value in zip(node.value.keys, node.value.values):
                        if isinstance(key, ast.Constant) and isinstance(key.value, str):
                            rows.append(dict(kind='custom_op_mapping', target=key.value,
                                replacement=qualify(value, imports), line=value.lineno,
                                conditions=list(conditions), activation=list(scope)))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Name) and call.func.id == 'setattr' and len(call.args) == 3:
                obj = qualify(call.args[0], imports)
                if obj.startswith(('vllm.', 'vllm_ascend.')):
                    rows.append(dict(kind='setattr', target=obj, attribute=ast.unparse(call.args[1]),
                        replacement=qualify(call.args[2], imports), line=node.lineno,
                        conditions=list(conditions), activation=list(scope)))
            if ast.unparse(call.func) == 'REGISTERED_ASCEND_OPS.update' and call.args and isinstance(call.args[0], ast.Dict):
                for key, value in zip(call.args[0].keys, call.args[0].values):
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        rows.append(dict(kind='custom_op_conditional_override', target=key.value,
                            replacement=qualify(value, imports), line=value.lineno,
                            conditions=list(conditions), activation=list(scope)))
    return rows


def source_bytes(path):
    actual=Path('\\\\?\\'+str(path.resolve())) if os.name=='nt' else path
    return actual.read_bytes()


def source_ref(path, root):
    return dict(path=path.relative_to(root).as_posix(), sha256=hashlib.sha256(source_bytes(path)).hexdigest())


def module_source(root, name):
    path = root / (name.replace('.', '/') + '.py')
    if path.exists():
        return path
    path = root / name.replace('.', '/') / '__init__.py'
    return path if path.exists() else None


def extract(profile):
    root = SOURCE / profile
    upstream = root / 'vllm/model_executor/models/registry.py'
    ascend = root / 'vllm_ascend/models/__init__.py'
    base = upstream_registry(upstream.read_text(encoding='utf8'))
    overrides, unresolved = ascend_overrides(ascend.read_text(encoding='utf8'))
    final = {k: dict(architecture=k, upstream=v, implementation=v, registration='upstream') for k, v in base.items()}
    for row in overrides:
        if row['conditions']:
            final.setdefault(row['architecture'], dict(architecture=row['architecture'])).setdefault('conditional_overrides', []).append(row)
            continue
        final[row['architecture']] = dict(architecture=row['architecture'], upstream=base.get(row['architecture']),
            implementation=row['implementation'], registration='ascend_model_plugin', registration_line=row['line'])
    for row in final.values():
        path = module_source(root, row.get('implementation', '').partition(':')[0])
        row['implementation_source'] = source_ref(path, root) if path else None
        row['runtime_support_claimed'] = False
        # Publish module and class separately, without duplicating architecture
        # names in a long opaque identifier (misclassified as a key by GitHub).
        for field in ('upstream', 'implementation'):
            value = row.get(field)
            if value:
                module, _, cls = value.partition(':')
                row[field] = dict(module=module, **(
                    {'class_is_architecture': True} if cls == row['architecture'] else {'class_name': cls}))
    patches = []
    # Ascend model packages also replace upstream globals at import time.
    # Restricting this scan to patch/ misses Qwen4 QSA, HC and SP wiring.
    files = list((root / 'vllm_ascend').rglob('*.py'))
    for path in sorted(files):
        module = path.relative_to(root).with_suffix('').as_posix().replace('/', '.')
        entries = patch_declarations(source_bytes(path).decode('utf8'), module)
        if entries:
            patches.append(dict(**source_ref(path, root), declarations=entries))
    return dict(schema='p3.static-architecture-registry.v1', image_digest=IMAGES[profile],
        static_scope='Registered entry classes with ascend_model plugin enabled; not a claim of model executability or fault support.',
        registry_sources=[source_ref(upstream, root), source_ref(ascend, root)],
        architectures=sorted(final.values(), key=lambda r: r['architecture']), unresolved_registrations=unresolved,
        patches=patches, patch_scope='Declared replacements and conditions; callable activation and conditional precedence require component review.',
        counts=dict(upstream=len(base), ascend_registration_calls=len(overrides), final=len(final),
                    patch_files=len(patches), patch_declarations=sum(len(p['declarations']) for p in patches)),
        source_only=True, devices=False, weights_loaded=False, qualification_granted=False)


def main():
    for profile in IMAGES:
        value = extract(profile)
        path = DOC / ('p3-architecture-registry-' + profile + '-20261210.json')
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print(profile, json.dumps(value['counts']), 'unresolved', len(value['unresolved_registrations']))


if __name__ == '__main__':
    main()
