"""Read-only comparison baseline for the sealed Qwen4 review kit.

No imports from the product, no dynamic execution of archive members, no access
to a running service. A stable comparison is never permission to inject.
"""
import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import resolve_name
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode()


def unique_rows(ledger):
    numbers = [row['row'] for row in ledger['rows']]
    need(all(type(i) is int for i in numbers) and sorted(numbers) == list(range(1, 42)), 'LEDGER_ROWS')
    return sorted(numbers)


def contract_key(task, record, environment):
    """Visible contract only. Evidence and implementation changes are separate."""
    need(task == record['task'] == environment['DCAT_DEDICATED_TASK'], 'TASK_SCOPE')
    return dict(task=task, environment=environment, **{k: record[k] for k in (
        'public', 'internal', 'alias', 'rows', 'semantic', 'operation', 'projection',
        'target_filter', 'recovery', 'dcat', 'registry')})


def contracts(index, prior):
    need(index['authorization'] is None and index['qualification_granted'] is False
         and index['field_elf_proven'] is False, 'OFFLINE_ONLY')
    combos = {}
    for task, profile in index['tasks'].items():
        for r in profile['records']:
            key = task, r['public']
            need(key not in combos, 'DUPLICATE_TASK_PUBLIC')
            need(r['actual_84'] is None and r['field_authority'] is None, 'FIELD_CLAIM')
            payload = contract_key(task, r, profile['environment'])
            row = r['semantic']['row']
            need(type(row) is int and row in r['rows'] and 1 <= row <= 41, 'ROW_LINK')
            need((r['recovery'] == 'RESTART_REQUIRED') ==
                 (profile['environment'].get('DCAT_DEDICATED_RECOVERY') == 'RESTART_REQUIRED'),
                 'RECOVERY_DECLARATION')
            entry = dict(task=task, public=r['public'], row=row, primitive=r['operation']['primitive_id'],
                         version=r['operation']['semantic_version'], mode=r['operation']['mode'],
                         reader_role=r['semantic']['consumer_role'], selection=r['target_filter'],
                         recovery=r['recovery'], basis=r['basis'], contract_digest=digest(canonical(payload)),
                         candidate_digest=digest(canonical(r['candidate_functions'])),
                         evidence_digest=digest(canonical(r['blue'])))
            if r['projection']:
                p = r['projection']
                need(p['default_keys'] == p['family_keys'] + p['other_family_keys']
                     and p['family_keys'] == p['selected_keys'] + p['excluded_keys']
                     and p['selected_keys'] == p['boundary_keys'] + p['opaque_down_projection_keys'],
                     'PROJECTION_SCOPE')
                entry['logical_keys'] = [p[k] for k in ('default_keys', 'selected_keys', 'boundary_keys')]
            combos[key] = entry
    need(len(index['tasks']) == 14 and len(combos) == 44 and len({k[1] for k in combos}) == 35,
         'TASK_COVERAGE')
    need(Counter(r['basis'] for r in combos.values()) ==
         {'blue_same_wheel': 20, 'prior_only': 22, 'no_device_receipt': 2}, 'EVIDENCE_SCOPE')
    need(Counter(r['recovery'] for r in combos.values()) ==
         {'ONLINE_CHECK_REQUIRED': 39, 'BOUNDED_SNAPSHOT': 3, 'RESTART_REQUIRED': 2}, 'RECOVERY_SCOPE')
    need({(r['task'], r['public']) for r in prior['records']} ==
         {k for k, v in combos.items() if v['basis'] == 'prior_only'}, 'HISTORICAL_LINK')
    uncovered = sorted(set(range(1, 42)) - {r['row'] for r in combos.values()})
    need(len(uncovered) == 11 and uncovered == index['descriptors']['without_named_variant'], 'ROW_SCOPE')
    return [combos[k] for k in sorted(combos)]


def module_name(path):
    return path[:-3].replace('/', '.').removesuffix('.__init__')


def imports(tree, path, modules):
    """Import candidates include local and conditional imports, not proof of execution."""
    found = set()
    package = module_name(path)
    if not path.endswith('/__init__.py'):
        package = package.rpartition('.')[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name('.' * node.level + (node.module or ''), package)
            found.add(base)
            found.update(base + '.' + alias.name for alias in node.names)
    return sorted(found & modules)


def literal_sites(tree):
    """Find full digest-shaped string literals. Keep data, keys and comparisons distinct."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    definitions = defaultdict(list)
    for literal in ast.walk(tree):
        if not isinstance(literal, ast.Constant) or not isinstance(literal.value, str):
            continue
        if not re.fullmatch('[0-9a-fA-F]{64}', literal.value):
            continue
        parent = parents.get(literal)
        role = 'key' if isinstance(parent, ast.Dict) and literal in parent.keys else 'value'
        label = '<module>'
        while parent:
            if isinstance(parent, ast.Compare):
                role = 'comparison'
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                label = parent.name
                break
            if isinstance(parent, (ast.Assign, ast.AnnAssign)):
                target = parent.targets[0] if isinstance(parent, ast.Assign) else parent.target
                label = ast.unparse(target)
                break
            parent = parents.get(parent)
        definitions[label, role].append(literal.lineno)
    return [dict(symbol=name, usage=role, lines=sorted(numbers))
            for (name, role), numbers in sorted(definitions.items())]


def source_index(files):
    """Inventory only. A graph edge or a constant cannot grant or deny compatibility."""
    modules = {module_name(p) for p in files}
    need(len(modules) == len(files), 'DUPLICATE_MODULE')
    users = defaultdict(set)
    declarations = {}
    for path, raw in sorted(files.items()):
        tree = ast.parse(raw, filename=path)
        for dep in imports(tree, path, modules):
            users[dep].add(module_name(path))
        sites = literal_sites(tree)
        if sites:
            declarations[path] = sites
    for path, sites in list(declarations.items()):
        declarations[path] = dict(definitions=sites, importers=sorted(users[module_name(path)]))
    return dict(scope='Python literals, static import candidates only. No runtime classification.',
                modules=len(modules), files_with_literals=len(declarations),
                occurrences=sum(len(d['lines']) for e in declarations.values() for d in e['definitions']),
                files=declarations)


def members(raw):
    with ZipFile(BytesIO(raw)) as handle:
        need(len(set(handle.namelist())) == len(handle.namelist()), 'DUPLICATE_MEMBER')
        return {n: handle.read(n) for n in handle.namelist() if not n.endswith('/')}


def snapshot(kit, docs):
    refs = ('paired-kit-config-dev179.json', 'paired-evidence-dev179b.json',
            'paired-impact-dev179a.json', 'paired-reuse-dev179.json', 'paired-limits-dev179.json',
            'q4-41.json', 'v41-41.json')
    data = {f: (docs / f).read_bytes() for f in refs}
    approved = json.loads(data[refs[0]])
    raw = kit.read_bytes()
    need(digest(raw) == approved['zip']['archive'], 'REVIEW_ARCHIVE')
    outer = members(raw)
    index = json.loads(outer['index.json'])
    need(digest(data[refs[1]]) == index['baseline_sha256'], 'BASELINE_RECEIPT')
    need(index['summary'] == approved['product']['summary'], 'SCOPE_SUMMARY')
    for f in refs[-2:]:
        unique_rows(json.loads(data[f]))
    client = outer['q4-validation.pyz']
    wheel = outer[index['wheel_name']]
    need(digest(wheel) == index['wheel'] == approved['product']['wheel']
         and digest(client) == index['client'] == approved['product']['client']
         and index['implementation'] == approved['product']['implementation'], 'SEALED_PAIR')
    parts = {'wheel': members(wheel), 'client': members(client),
             'kit': {'tools/service_release/paired_kit_check.py': outer['preflight.py']}}
    files = {}
    for package in parts.values():
        for path, source in package.items():
            if path.endswith('.py'):
                need(path not in files, 'OVERLAPPING_MODULE')
                files[path] = source
    return dict(schema='blue.r0.1', reference_commit='3c43f01829a932e87d2955ca3554b0bfdae73807',
                archive=digest(raw), wheel=index['wheel'], implementation=index['implementation'],
                client=index['client'], embedded_check=digest(outer['preflight.py']),
                evidence={n: digest(b) for n, b in data.items()},
                product_resources={p: digest(b) for p, b in parts['wheel'].items() if p.endswith('.json')},
                tasks=index['summary'], descriptors=index['descriptors'],
                combinations=contracts(index, json.loads(data[refs[3]])), source_index=source_index(files),
                field_elf_proven=False, qualification_granted=False, device_used=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--create', type=Path)
    mode.add_argument('--verify', type=Path)
    args = parser.parse_args()
    result = snapshot(args.kit, args.evidence)
    blob = (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    if args.create:
        with args.create.open('xb') as stream:
            stream.write(blob)
    else:
        need(args.verify.read_bytes() == blob, 'BASELINE_DRIFT')
    print(json.dumps(dict(sha256=digest(blob), modules=result['source_index']['modules'],
                          literals=result['source_index']['occurrences'],
                          combinations=len(result['combinations']), qualification_granted=False)))


if __name__ == '__main__':
    main()
