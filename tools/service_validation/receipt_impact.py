"""Compare the actual historical wheels with a reviewed implementation map.

Static comparison only. Never import a historical wheel or promote its receipts.
The current reviewed symbols are anchors for a human dependency review. An old
adapter may have reached a different call site or loaded another backend.
"""
import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from tools.service_release.install_check import contents
from .contract_trace import digest, exact_rows, need, unique
from .implementation_map import _symbol


GROUPS = ('calculation', 'common_context', 'model_context')
HISTORY = ('legacy_installed', 'dedicated', 'selection_reviews')


def wheels(roots, requested):
    """Only accept content-addressed artifacts. A version or filename never suffices."""
    found = {}
    for root in roots:
        root = Path(root)
        for meta in sorted([*root.glob('artifact-dev*/build.json'),
                            *root.glob('dcat-blue-1215-service-*/in/build.json')]):
            desc = json.loads(meta.read_bytes())
            key = desc.get('sha256')
            if key not in requested or key in found:
                continue
            name = desc['wheel']
            need(Path(name).name == name and name.endswith('.whl'), 'WHEEL_NAME')
            path = meta.parent / name
            if path.is_file():
                need(digest(path) == key, 'WHEEL_DIGEST')
                found[key] = path
    need(set(found) == requested, 'MISSING_WHEEL:' + ','.join(sorted(requested-set(found))))
    return found


def load(path, expected):
    data = Path(path).read_bytes()
    need(sha256(data).hexdigest() == expected, 'WHEEL_DIGEST')
    stream = BytesIO(data)
    files = contents(stream)
    with ZipFile(stream) as archive:
        # Console entry points, native plugin registrations and requirements
        # live outside the importable package tree.
        for name in ('entry_points.txt', 'METADATA'):
            keys = [k for k in archive.namelist() if k.endswith('.dist-info/'+name)]
            need(len(keys) <= 1, 'AMBIGUOUS_METADATA')
            if keys:
                files['.dist-info/'+name] = sha256(archive.read(keys[0])).hexdigest()
    return stream, files


def symbols(stream, files, locations):
    by_file = defaultdict(list)
    out = {}
    for name, record in locations.items():
        by_file[record['file']].append(name)
    with ZipFile(stream) as archive:
        for module, names in by_file.items():
            if module not in files:
                out.update({k:dict(status='file_absent') for k in names})
                continue
            prefix = module.removesuffix('.py').replace('/', '.') + '.'
            source = archive.read(module)
            tree = ast.parse(source, filename=module)
            lines = source.splitlines(keepends=True)
            for name in names:
                need(name.startswith(prefix), 'SYMBOL_ID')
                try:
                    node = _symbol(tree, name[len(prefix):])
                except ValueError:
                    out[name] = dict(status='unresolved')
                    continue
                start = min([node.lineno] + [i.lineno for i in node.decorator_list])
                raw = b''.join(lines[start-1:node.end_lineno])
                out[name] = dict(status='found', first=start, last=node.end_lineno,
                                 sha256=sha256(raw).hexdigest())
    return out


def compare(current, previous, locations, old_symbols):
    differences = {}
    for path in sorted(current.keys() | previous.keys()):
        if current.get(path) != previous.get(path):
            differences[path] = dict(before=previous.get(path), after=current.get(path))
    changes = {}
    for name, item in old_symbols.items():
        ref = locations[name]
        if item['status'] != 'found':
            status = item['status']
        elif item['sha256'] != ref['sha256']:
            status = 'changed'
        elif ref['file'] in differences:
            status = 'same_function_changed_module'
        else:
            status = 'same_module'
        changes[name] = dict(item, status=status)
    return dict(files=differences, symbols=changes)


def receipt_rows(bundle):
    index = bundle['implementation']['by_model']
    need(set(index) == set(bundle['scope_by_model']) == {'q4','v41'}, 'MODEL_KEYS')
    for model, table in bundle['scope_by_model'].items():
        variants = unique(index[model], lambda x:(x['row'], x['public']), 'CURRENT_VARIANTS')
        n = 0
        for row, r in exact_rows(table['rows'], 'ROWS').items():
            for kind in HISTORY:
                for item in r[kind]:
                    n += 1
                    need(item['source'] in bundle['files'], 'UNLINKED_RECEIPT')
                    desc = variants.get((row,item['public']))
                    if kind == 'selection_reviews' and desc and 'selection_context' in desc:
                        chosen = desc['selection_context'].get(item['protocol'])
                        need(chosen is not None and set(chosen) == set(GROUPS) and
                             chosen['calculation'] and chosen['model_context'], 'SELECTION_CONTEXT')
                        desc = dict(desc, **chosen)
                    yield model, row, kind, item, desc
        need(n == table['summary']['evidence']['paired_records'], 'PAIR_COUNT')


def version_relation(item, declared):
    if declared is None:
        return 'no_current_binding'
    if item.get('internal', declared['internal']) != declared['internal']:
        return 'renamed'
    if item.get('primitive_id') and item['primitive_id']!=declared.get('primitive_id'):
        return 'different_primitive'
    if item['version'] is None:
        return 'not_recorded'
    return 'same_label' if item['version'] == declared['semantic_version'] else 'changed'


def compare_trace(trace, current_artifact, roots):
    """Verify the linked records and original wheel bytes before computing deltas."""
    raw = Path(trace).read_bytes()
    bundle = json.loads(raw)
    index = bundle['implementation']
    need(bundle['candidate_frozen'] is False and bundle['qualification_granted'] is False
         and index['qualification_granted'] is False, 'TRACE_BOUNDARY')
    for name, expected in bundle['files'].items():
        need(Path(name).name == name and digest(Path(trace).parent / name) == expected,
             'STALE_REFERENCE:'+name)
    stream, baseline = load(current_artifact, index['wheel'])
    need(all(baseline[path] == value for path,value in index['modules'].items()),
         'CURRENT_MODULE')
    locations = index['functions']
    current = symbols(stream, baseline, locations)
    need(current == {name:dict(status='found', **{k:v for k,v in record.items() if k != 'file'})
                     for name,record in locations.items()}, 'CURRENT_SYMBOL')
    links = list(receipt_rows(bundle))
    artifacts = wheels(roots, {item['artifact'] for _,_,_,item,_ in links})
    requested = defaultdict(set)
    for _,_,_,item,desc in links:
        if desc:
            requested[item['artifact']].update(k for group in GROUPS for k in desc[group])

    changes = {}
    for key, path in sorted(artifacts.items()):
        old, payload = load(path, key)
        only = {k:locations[k] for k in sorted(requested[key])}
        old_symbols = symbols(old, payload, only)
        changes[key] = compare(baseline, payload, only, old_symbols)

    records = []
    for model,row,kind,item,desc in links:
        wheel = item['artifact']
        evidence = changes[wheel]['symbols']
        refs = {group:{name:evidence[name]['status'] for name in desc[group]}
                for group in GROUPS} if desc else {}
        selected = kind == 'selection_reviews' and desc is not None and 'selection_context' in desc
        records.append(dict(model=model,row=row,kind=kind,public=item['public'],
                            protocol=item.get('protocol'),
                            comparison_scope=('reviewed_protocol' if selected else
                                'catalogue_only' if desc else 'not_mapped'),
                            prior_version=item['version'],prior_wheel=wheel,
                            prior_archive=item['archive'],source=item['source'],
                            source_sha256=bundle['files'][item['source']],
                            version_relation=version_relation(item,desc),
                            current_version=desc['semantic_version'] if desc else None,
                            current_primitive_id=desc.get('primitive_id') if desc else None,
                            prior_primitive_id=item.get('primitive_id'),
                            prior_state_restored=item['state_restored'],anchors=refs,
                            qualification_granted=False))
    unique(records,lambda r:(r['model'],r['row'],r['public'],r['source'],r['prior_archive']),
           'PAIR_LINK')
    summary = {}
    for model in sorted(index['by_model']):
        rows = [r for r in records if r['model']==model]
        summary[model] = dict(pairs=len(rows), versions=dict(Counter(r['version_relation'] for r in rows)),
            by_group={group:group_counts(rows, group) for group in GROUPS})
    return dict(schema='receipt-source-comparison.1', current=index['wheel'],
                reviewed_trace=sha256(raw).hexdigest(), trace=Path(trace).name,
                summary=summary, prior_wheels=changes, pairs=records, qualification_granted=False,
                scope='Current reviewed function bytes, module changes, and payload drift. '
                      'A matching anchor does not establish invocation, runtime identity or recovery.',
                verifier={p.name:digest(p) for p in (
                    Path(__file__), Path(__file__).with_name('implementation_map.py'),
                    Path(__file__).with_name('contract_trace.py'),
                    Path(__file__).parents[1]/'service_release/install_check.py')})


def group_counts(rows, group):
    """A changed function and a missing one may coexist. Keep all per-function results."""
    reasons = Counter()
    for row in rows:
        states = set(row['anchors'].get(group,{}).values())
        if not states:
            reasons['not_mapped'] += 1
        elif states & {'file_absent','unresolved'}:
            reasons['not_resolved'] += 1
        elif 'changed' in states:
            reasons['changed'] += 1
        elif 'same_function_changed_module' in states:
            reasons['same_functions_other_changes'] += 1
        else:
            need(states=={'same_module'},'UNKNOWN_STATUS')
            reasons['same_modules'] += 1
    return dict(reasons)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('trace', type=Path)
    cli.add_argument('wheel', type=Path)
    cli.add_argument('roots', type=Path, nargs='+')
    args = cli.parse_args()
    result = compare_trace(args.trace, args.wheel, args.roots)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
