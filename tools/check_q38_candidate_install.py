"""Verify installed candidate bytes and entry points without creating a Worker."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys


def check(site, candidate):
    site, candidate = Path(site).resolve(), Path(candidate).resolve()
    sys.path.insert(0, str(site))
    manifest = json.loads((candidate/'candidate-manifest.json').read_bytes())
    source = json.loads((candidate/'source-manifest.json').read_bytes())
    if manifest['source_commit'] != source['source_commit']:
        raise ValueError('CANDIDATE_SOURCE_COMMIT_MISMATCH')
    issues = []
    for item in manifest['files']:
        raw = (candidate/item['path']).read_bytes()
        if len(raw) != item['bytes'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
            issues.append('ARTIFACT_SHA:' + item['path'])
    by = {item['path']:item for item in source['files']}
    versions, entries, checked = {}, {}, []
    for name in ('demoncatpfi','demoncat-worker-extension','demoncat-fault39-core'):
        dist = importlib.metadata.distribution(name)
        versions[name] = dist.version
        if Path(dist.locate_file('')).resolve() != site:
            issues.append('DISTRIBUTION_ORIGIN:' + name)
        for item in dist.files or []:
            rel = str(item).replace('\\','/')
            if not rel.endswith(('.py','.json')) or '.dist-info/' in rel or rel.startswith('../'):
                continue
            matched = next((n for n in (rel,'src/'+rel,'fault39/src/'+rel) if n in by),None)
            if matched is None:
                issues.append('UNREVIEWED_INSTALLED_SOURCE:' + rel)
                continue
            raw = Path(dist.locate_file(item)).read_bytes()
            if hashlib.sha256(raw).hexdigest() != by[matched]['sha256']:
                issues.append('INSTALLED_SOURCE_SHA:' + rel)
            checked.append(rel)
        for entry in dist.entry_points:
            if entry.group == 'console_scripts':
                entries.setdefault(entry.name, []).append(entry.value)
    for name, expected in {'dcatpfi-registry':'dcatpfi_tools.registry:main',
                           'dcat-compat':'dcatpfi_tools.dcat_compat:main'}.items():
        if entries.get(name) != [expected]:
            issues.append('ENTRY_POINT:' + name)
    if 'dcatpfi_tools.product:main' not in entries.get('dcatpfi-product',[]):
        issues.append('ENTRY_POINT:dcatpfi-product')
    origins = {}
    for name in ('dcatpfi_tools.registry','dcatpfi_tools.product','dcatpfi_tools.dcat_compat',
                 'fault_injection.product_contract',
                 'demoncat.runtime.vllm_ascend.worker_extension.product_cli_entry'):
        module = importlib.import_module(name)
        origin = Path(module.__file__).resolve(); origins[name] = str(origin)
        if not origin.is_relative_to(site):
            issues.append('IMPORT_ORIGIN:' + name)
    if not (site/'dcatpfi_tools/metadata.json').is_file():
        issues.append('REGISTRY_METADATA_NOT_INSTALLED')
    return dict(schema='dcat.q38.install_candidate.check.v1', passed=not issues,
        issues=issues, source_commit=manifest['source_commit'], versions=versions,
        installed_files_checked=len(checked), entries=entries, imports=origins,
        worker_created=False, qualification_granted=False, final_identity_verified=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--site',required=True)
    parser.add_argument('--candidate',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=check(args.site,args.candidate)
    with Path(args.output).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=result['passed'],issues=result['issues'],
                         installed_files_checked=result['installed_files_checked'])))
    raise SystemExit(not result['passed'])
