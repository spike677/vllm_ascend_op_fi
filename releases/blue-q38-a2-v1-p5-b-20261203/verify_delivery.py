"""Check portable P5-B bytes and, with installed wheels, all 49 proof chains."""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path


def require(value, code):
    if not value:
        raise ValueError(code)


def load(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def inside(root, name):
    require(isinstance(name, str) and '\\' not in name and not Path(name).is_absolute(), 'UNSAFE_PACKAGE_PATH')
    target = (root / name).resolve()
    require(target.is_relative_to(root.resolve()) and target != root.resolve(), 'PACKAGE_PATH_ESCAPE')
    return target


def restore(root, archive, expected, *, write):
    archive = Path(archive)
    require(archive.stat().st_size == expected['bytes'] and sha(archive) == expected['sha256'], 'ORIGINAL_ARCHIVE_SHA_MISMATCH')
    registration = inside(Path(root), 'registration')
    seen = set()
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            name = item.filename
            require(re.fullmatch(r'originals/[0-9a-f]{64}', name) is not None
                    and name not in seen and not item.is_dir(), 'ORIGINAL_ARCHIVE_NAME_INVALID')
            seen.add(name)
            target = inside(registration, name)
            if not write:
                continue
            digest = name.split('/')[1]
            if target.exists():
                require(sha(target) == digest, 'EXISTING_ORIGINAL_SHA_MISMATCH')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with source.open(item) as src, target.open('xb') as dst:
                for data in iter(lambda: src.read(8 * 1024 * 1024), b''):
                    h.update(data)
                    dst.write(data)
            require(h.hexdigest() == digest, 'RESTORED_ORIGINAL_SHA_MISMATCH')
    require(len(seen) == expected['objects'], 'ORIGINAL_ARCHIVE_COUNT_MISMATCH')
    return len(seen)


def verify(root, archive=None, *, restore_originals=False, review_chains=False):
    root = Path(root).resolve()
    manifest = load(root / 'manifest.json')
    require(manifest.get('status') == 'P5_B_A2_026_FORMAL_FINAL'
            and manifest.get('counts') == {'FORMAL_PASS': 49}, 'P5_B_FINAL_MANIFEST_REQUIRED')
    names = set()
    for row in manifest['files']:
        require(row['path'] not in names, 'DUPLICATE_MANIFEST_PATH')
        names.add(row['path'])
        path = inside(root, row['path'])
        require(path.is_file() and path.stat().st_size == row['bytes']
                and sha(path) == row['sha256'], 'CORE_BYTES_MISMATCH:' + row['path'])
    print('CORE_BYTES_VERIFIED', len(names), flush=True)
    require(not restore_originals or archive is not None, 'ORIGINAL_ARCHIVE_REQUIRED')
    if archive:
        print('ORIGINAL_OBJECTS_VERIFIED', restore(root, archive, manifest['original_archive'], write=restore_originals), flush=True)
    if review_chains:
        from dcatpfi_tools.records import digest, export_cfe, verify_l3, verify_evidence
        import dcatpfi_tools
        from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
        reg = root / 'registration'
        authority = validate(load(reg / 'formal-registry.json'))
        authority_sha = sha(reg / 'formal-registry.json')
        require(authority_sha == manifest['authority_registry_sha256'], 'TESTED_AUTHORITY_SHA_CHANGED')
        records = load(reg / 'l3.json')['records']
        verify_l3(records)
        require(len(records) == 49 and {r['mechanism'] for r in records} == set(manifest['mechanisms']), 'P5_B_49_NAMES_REQUIRED')
        metadata = load(Path(dcatpfi_tools.__file__).parent / 'metadata.json')['mechanisms']
        cfe, exported = export_cfe(metadata, records, 'PRODUCT_REGISTERED')
        require((reg / 'registered.cfe').read_bytes() == cfe.encode('utf8')
                and set(exported) == set(manifest['mechanisms']), 'REGISTERED_CFE_RECORD_MISMATCH')
        require(authority['implementation_sha256'] == manifest['implementation_sha256'], 'AUTHORITY_IMPLEMENTATION_MISMATCH')
        for row in records:
            require(row['implementation_sha256'] == manifest['implementation_sha256']
                    and row.get('formal_execution', {}).get('status') == 'OBSERVED_ALL_RANK_NO_PERMIT'
                    and row.get('authority_registry_sha256') == authority_sha, 'FORMAL_EXECUTION_UNPROVEN')
            old = [r['l3'] for r in authority['records'] if r['l3']['mechanism'] == row['mechanism']]
            require(len(old) == 1 and row['admission_record_sha256'] == digest(dict(
                registry=authority_sha, l3=old[0]['registration_sha256'])), 'ADMISSION_TOKEN_CHANGED')
            require(verify_evidence(row, reg)['status'] == 'PASSED', 'PROOF_CHAIN_FAILED')
            print('CHAIN_VERIFIED', row['mechanism'], flush=True)
        sys.path.insert(0, str(root / 'build-tools'))
        from review_r7_large import check
        large = root / 'large/cross_text/evidence'
        result = check(load(large / 'report.json'), large, authority, authority_sha)
        require(result['status'] == 'R7_LARGE_CLI_ORIGINALS_VERIFIED', 'LARGE_CLI_PROOF_FAILED')
        print('ALL_49_CHAINS_AND_LARGE_CLI_VERIFIED', flush=True)
    return dict(status='P5_B_DELIVERY_VERIFIED', core_files=len(names), chains_reviewed=49 if review_chains else 0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--core-dir', required=True)
    p.add_argument('--archive')
    p.add_argument('--restore-originals', action='store_true')
    p.add_argument('--review-chains', action='store_true')
    a = vars(p.parse_args()); a['root'] = a.pop('core_dir')
    print(json.dumps(verify(**a)))
