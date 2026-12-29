"""Reconcile the archived offline container logs with a second, clean catalogue read."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

from .install_check import contents, digest, need


def sha(path):
    return digest(path.read_bytes())


def read(path):
    return json.loads(path.read_bytes())


def installed_catalogue(wheel):
    with tempfile.TemporaryDirectory(prefix='dcat-roles-') as tmp:
        target = Path(tmp).resolve()/'instance'
        venv.EnvBuilder(with_pip=False).create(target)
        python = target / ('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        env = {k:v for k,v in os.environ.items()
               if not k.upper().startswith(('PYTHON','PIP_','DCAT','VLLM','VIRTUAL_ENV'))}
        subprocess.run([sys.executable,'-I','-B','-m','pip','--python',python,
                        '--disable-pip-version-check','install','--no-index','--no-deps',
                        '--no-compile','--no-cache-dir',wheel.resolve()], cwd=tmp,env=env,
                       check=True,capture_output=True, timeout=120)
        result = subprocess.run([python,'-I','-B',Path(__file__).with_name('image_check.py'),'--catalogue'],
                                cwd=tmp,env=env,check=True,capture_output=True,timeout=60)
        return json.loads(result.stdout)


def parse(marker, data):
    lines = [line[len(marker):] for line in data.splitlines() if line.startswith(marker)]
    need(len(lines)==1,'LOG_MARKER')
    return json.loads(lines[0])


def reconcile_readers(logged, roles):
    need(logged.keys()==roles.keys(), 'NAMES')
    changes = {}
    for name, target in roles.items():
        observed = dict(logged[name])
        actual = dict(target)
        default = actual.pop('base_version')
        if 'base_version' in observed:
            need(observed.pop('base_version')==default and observed==actual,'RESOLVED_ROLE')
        elif observed.get('version')!=actual['version']:
            # Version 1 of the collector logged the generic Contract.version only.
            need(observed.get('version')==default, 'UNEXPLAINED_VERSION')
            changes[name] = dict(original=default, resolved=actual['version'])
            observed['version'] = actual['version']
        need(observed==actual, 'UNEXPLAINED_CONTRACT')
    return changes


def verify_capture(key, raw, ref, roles, payload):
    profile = 'q4' if key.startswith('q') else 'v41'
    tp = 2 if profile=='q4' else 8
    prior = ref['images'][key]
    need(parse(b'POSIX_PASS ',raw)==ref['posix'] and b'\nOK\n' in raw, 'POSIX_RECEIPT')
    item = parse(b'CHECKED_IMAGE ',raw)
    need(item['image']==prior['image'] and item['key']==key
         and all(item[k]==ref[k] for k in ('wheel','implementation','plan','cfe')), 'INSTALL')
    need(item['parsed']['source']==prior['config'] and item['operators']==prior['operators']
         and item['api']==1 and item['dp']==2 and item['tp']==tp and item['ep_expected']==2*tp
         and 'dcatpfi_service' not in item['plugins'], 'STACK')
    need(all(item[k] is False for k in ('actual_field_parameters_verified','actual_routing_proven',
         'engines_started','loaded_model','trial','bound','qualification_granted','devices_used')), 'SCOPE')
    need(set(item['classes'])==set(ref['required_classes']), 'CLASSES')
    for spec,value in item['classes'].items():
        need(payload.get(spec.split(':')[0].replace('.','/')+'.py')==value, 'CLASS_BYTES')
    need(item['actual_imports'] and all(payload.get(k)==v for k,v in item['actual_imports'].items()),
         'LOADED_BYTES')
    files = item['sources']
    need(files.keys()==prior['files'].keys() and files and all(
        f['prior_matched'] and f['unchanged'] and f['sha256']==f['prior']==prior['files'][k]['sha256']
        for k,f in files.items()), 'SOURCE_DELTA')
    layouts = item['experts']['layouts']
    need(item['experts']['synthetic'] and not item['experts']['initialized_group']
         and not item['experts']['observed_dispatch'] and len(layouts)==4*tp
         and {(row['dp_rank'],row['ep_rank'],row['ep_size'],row['sp_size'])for row in layouts}==
         {(rank//tp,rank,2*tp,sp) for rank in range(2*tp) for sp in (1,tp)},'CONFIG_LAYOUTS')
    if profile=='v41':
        full = item['parsed']['full']
        need(full['reference_match'] and not full['bound'] and not full['device_used']
             and not full['actual_routing_proven'] and not full['loaded_model']
             and not full['qualification_granted'], 'REFERENCE_SCOPE')
    corrections = reconcile_readers(item['readers'],roles[profile])
    return dict(raw_sha256=digest(raw), key=key, version=item['version'],
                metadata=prior['config'], reference=item['reference'], image=item['image'],
                versions=item['versions'], api=1, dp=2, tp=tp, ep_expected=2*tp,
                classes=len(item['classes']), imports=len(item['actual_imports']), sources=len(files),
                variants=len(roles[profile]), generic_version_corrections=corrections,
                layouts=len(layouts), torchcodec_missing=b"No module named 'torchcodec'" in raw,
                checks=ref['posix'], configured_only=True, loaded_model=False, devices_used=False,
                actual_routing_proven=False, qualification_granted=False)


def check_archive(inputs, expected):
    need(sha(inputs/'SHA256SUMS') == expected, 'SEAL')
    seen = {}
    for line in (inputs/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        key, name = line.split('  ',1)
        path = inputs/name
        need(path.resolve().is_relative_to(inputs.resolve()) and not path.is_symlink()
             and name not in seen and sha(path)==key, 'INPUT_DRIFT')
        seen[name]=key
    need(set(seen)=={p.relative_to(inputs).as_posix() for p in inputs.rglob('*')
                    if p.is_file() and p.name!='SHA256SUMS'}, 'EXTRA_INPUT')
    return seen

def reconcile(folder, build, sealed, input_sha, logs, prior):
    inputs = sealed/'in'
    seen = check_archive(inputs,input_sha)
    ref = read(inputs/'reference.json')
    wheel = inputs/build['wheel']
    need(sha(wheel)==build['sha256']==ref['wheel'] and
         ref['required_classes']==build['dependencies']['required_classes'], 'MIXED')
    payload = contents(wheel)
    catalogue = installed_catalogue(wheel)
    need(catalogue['implementation']==ref['implementation'], 'CATALOGUE_INSTALL')
    need(set(logs)==set(ref['images'])=={'q2','q3','v2','v3'},'REQUIRED_STACKS')
    checks = {}
    for key, proof in logs.items():
        log = sealed/'review'/(key+'-offline.log')
        need(sha(log)==proof,'LOG_DRIFT')
        checks[key] = verify_capture(key, log.read_bytes(), ref, catalogue['roles'],payload)
    # Keep evidence about the prior wheel separate from this metadata check.
    trace = read(folder/prior)
    impl = trace['implementation']
    need(all(payload.get(k)==v for k,v in impl['modules'].items()), 'TRACKED_SOURCE_DELTA')
    for model, records in impl['by_model'].items():
        roles = catalogue['roles'][model]
        need(len(records)==len(roles) and set(roles)=={i['public'] for i in records}, 'ROLE_SET')
        for rec in records:
            role = roles[rec['public']]
            need(role['version']==rec['semantic_version'] and role['internal']==rec['internal']
                 and role['expected_reader']==rec['declared_reader'], 'SEMANTIC_DRIFT')
    overlap = []
    with (folder/'overlap169.tsv').open(encoding='utf-8',newline='') as src:
        for row in csv.DictReader(src,delimiter='\t'):
            name = row['module']
            need((name in payload)==(row['owner']=='demoncatpfi'), 'OWNER_DRIFT:'+name)
            outcome = ('isolated' if name not in payload else
                       'identical' if payload[name]==row['product'] else 'different')
            overlap.append(dict(module=name, baseline=row['product'], current=payload.get(name),
                                owner=row['owner'], classification=outcome))
    need(len(overlap)==len({r['module'] for r in overlap})==169, 'OVERLAP')
    return dict(scope='offline install and contract comparison', qualification_granted=False,
                evidence_carried_forward=False, supplied_by_wheel=False, input_sha256=input_sha,
                previous=sha(folder/prior), previous_wheel=impl['wheel'], image_checks=checks,
                installed_catalogue=catalogue, source_modules=len(impl['modules']),
                source_functions=len(impl['functions']), receipt_files=seen,
                tool_sha256={k:sha(Path(__file__).with_name(k)) for k in
                             ('image_check.py','review_images.py','install_check.py')},
                wheel=build['sha256'], commit=build['commit'], report_sha256=sha(folder/'overlap169.tsv'),
                overlap=overlap, owner_totals=dict(Counter(r['classification'] for r in overlap)))
