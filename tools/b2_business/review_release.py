"""Independently inspect the delivered ZIP before installing its exact wheels."""
import argparse, hashlib, json, zipfile
from pathlib import Path, PurePosixPath


def review(archive, expected_sha256, output):
    archive, output = Path(archive), Path(output)
    digest = lambda b: hashlib.sha256(b).hexdigest()
    if digest(archive.read_bytes()) != expected_sha256:
        raise ValueError('DELIVERY_ZIP_SHA_MISMATCH')
    if output.exists():
        raise ValueError('NEW_INDEPENDENT_EXTRACTION_REQUIRED')
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError('DUPLICATE_ZIP_MEMBER')
        for name in names:
            p = PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or name.endswith('/'):
                raise ValueError('UNSAFE_ZIP_MEMBER')
        files = {name: z.read(name) for name in names}
    manifest = json.loads(files['manifest.json'])
    declared = {x['path']: x for x in manifest['files']}
    if len(declared) != len(manifest['files']) or set(files) != set(declared) | {'manifest.json', 'SHA256SUMS'}:
        raise ValueError('DELIVERY_FILE_SET_MISMATCH')
    for name, spec in declared.items():
        if len(files[name]) != spec['bytes'] or digest(files[name]) != spec['sha256']:
            raise ValueError('DELIVERY_FILE_SHA_MISMATCH:' + name)
    sums = {}
    for line in files['SHA256SUMS'].decode().splitlines():
        sha, name = line.split('  ', 1)
        if name in sums or name not in files or digest(files[name]) != sha:
            raise ValueError('DELIVERY_SUMS_MISMATCH')
        sums[name] = sha
    if set(sums) != set(files) - {'SHA256SUMS'}:
        raise ValueError('DELIVERY_SUMS_INCOMPLETE')
    wheel_names = [n for n in files if n.startswith('wheels/')]
    if len(wheel_names) != 3 or any(files[n] != files['candidate/' + n] for n in wheel_names):
        raise ValueError('DELIVERED_WHEELS_DIFFER_FROM_TESTED_CANDIDATE')
    candidate = json.loads(files['candidate/candidate-manifest.json'])
    for spec in candidate['files']:
        if digest(files['candidate/' + spec['path']]) != spec['sha256']:
            raise ValueError('CANDIDATE_MEMBER_CHANGED')
    registry = json.loads(files['registration/formal-registry.json'])
    admission = json.loads(files['docs/formal-admission-review.json'])
    names = manifest['registered_mechanisms']
    if len(names) != 49 or len(set(names)) != 49 or set(names) != {r['l3']['mechanism'] for r in registry['records']}:
        raise ValueError('EXACT_49_REGISTRATION_REQUIRED')
    if candidate['source_commit'] != manifest['source_commit']:
        raise ValueError('SOURCE_IDENTITY_MISMATCH')
    if registry['implementation_sha256'] != manifest['implementation_sha256'] or registry['runtime_sha256'] != manifest['runtime_sha256']:
        raise ValueError('REGISTRY_IDENTITY_MISMATCH')
    registry_sha = digest(files['registration/formal-registry.json'])
    text_only=admission['status']=='TEXT_FORMAL_MIGRATION_VERIFIED'
    if text_only:
        migration=json.loads(files['docs/host-migration-review.json'])
        if (admission.get('scope_decision')!='e1d5a92a-text-only-host-migration' or manifest.get('formal_runtime_scope')!='TEXT_36_TWO_REPRESENTATIVES'
            or len(admission['mechanisms'])!=36 or len(manifest.get('deferred_formal_profiles',[]))!=4
            or migration['formal_admission_sha256']!=digest(files['docs/formal-admission-review.json'])
            or migration['status']!='REVIEWED_HOST_MIGRATION_PASSED'
            or set(admission['reviewed_migration']['representatives'])!={'18.api_half','external.row14_int8_token_post'}):raise ValueError('TEXT_MIGRATION_SCOPE_MISMATCH')
    if manifest['registry_sha256'] != registry_sha or admission['registry_sha256'] != registry_sha or admission['status'] not in ('ALL_FORMAL_PROFILES_VERIFIED','TEXT_FORMAL_MIGRATION_VERIFIED') or (not text_only and set(admission['mechanisms']) != set(names)) or not set(admission['mechanisms'])<=set(names):
        raise ValueError('FORMAL_ADMISSION_MISMATCH')
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
    validate(registry)
    output.mkdir(parents=True)
    for name, raw in files.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    result = dict(status='ZIP_BYTES_AND_AUTHORITY_VERIFIED_INSTALL_PENDING', zip_sha256=expected_sha256,
                  manifest_sha256=digest(files['manifest.json']), files=len(files), registered=49,
                  source_commit=manifest['source_commit'], implementation_sha256=manifest['implementation_sha256'],
                  registry_sha256=registry_sha, extracted=str(output), delivered_wheels_equal_candidate=True)
    output.with_suffix('.review.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('archive', 'expected-sha256', 'output'):
        parser.add_argument('--'+name, required=True)
    print(json.dumps(review(**vars(parser.parse_args()))))
