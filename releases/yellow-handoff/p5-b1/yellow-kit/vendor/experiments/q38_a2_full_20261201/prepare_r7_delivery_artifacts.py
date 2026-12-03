"""Prepare unchanged candidate/Native bytes, without claiming NPU qualification."""
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from dcatpfi_tools.records import load, sha_file


def prepare(provenance, old_native_preparation, output):
    proof = load(provenance); old = load(old_native_preparation); output = Path(output)
    if output.exists():
        raise ValueError('NEW_R7_ARTIFACT_DIRECTORY_REQUIRED')
    source = proof['source_commit']; files = proof['manifest']['files']
    queries = ''.join(source + ':' + name + '\n' for name in files).encode()
    git = subprocess.run(['git', 'cat-file', '--batch'], input=queries, capture_output=True, check=True)
    stream = io.BytesIO(git.stdout); contents = {}
    for name, expected in files.items():
        header = stream.readline().decode().strip().split()
        if len(header) != 3 or header[1] != 'blob':
            raise ValueError('R7_GIT_BLOB_MISSING:' + name)
        raw = stream.read(int(header[2]))
        if stream.read(1) != b'\n' or len(raw) != expected['bytes'] or hashlib.sha256(raw).hexdigest() != expected['sha256']:
            raise ValueError('R7_GIT_SOURCE_BYTES_MISMATCH:' + name)
        contents[name] = raw
    if stream.read():
        raise ValueError('R7_GIT_TRAILING_DATA')
    native = {}
    for name, expected in old['files'].items():
        if not name.startswith('native/'):
            continue
        path = Path(expected['path']) if 'path' in expected else Path(old_native_preparation).parent / 'evidence/P5-R6-artifact-preparation' / name
        if sha_file(path) != expected['sha256']:
            raise ValueError('R7_NATIVE_OR_RECEIPT_SHA_CHANGED:' + name)
        native[name] = path
    for role, filename in dict(postwrite='libdcat_postwrite.so', hccl_quant='libblue_hccl_quant.so', hccl_observe='libhccl_observe.so').items():
        if sha_file(native['native/' + filename]) != proof['manifest']['native'][role]['sha256']:
            raise ValueError('R7_NATIVE_IMPLEMENTATION_IDENTITY_MISMATCH')
    output.mkdir(parents=True)
    zip_path = output / ('implementation-source-' + str(len(contents)) + '.zip')
    with zipfile.ZipFile(zip_path, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, raw in contents.items():
            item = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)); item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    for name, path in native.items():
        target = output / name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
    with zipfile.ZipFile(zip_path) as archive:
        if set(archive.namelist()) != set(files) or any(hashlib.sha256(archive.read(n)).hexdigest() != v['sha256'] for n, v in files.items()):
            raise ValueError('R7_SOURCE_ARCHIVE_BYTES_CHANGED')
    records = {p.relative_to(output).as_posix():dict(path=p.as_posix(), bytes=p.stat().st_size, sha256=sha_file(p))
               for p in sorted(output.rglob('*')) if p.is_file()}
    result = dict(status='R7_DELIVERY_BYTES_PREPARED_NPU_PENDING', source_commit=source,
                  implementation_sha256=proof['implementation_sha256'], complete_identity_sources=len(contents),
                  native_receipts_checked=True, files=records, qualification_granted=False)
    (output / 'preparation.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf8', newline='\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('provenance', 'old-native-preparation', 'output'):
        p.add_argument('--' + key, required=True)
    print(json.dumps(prepare(**vars(p.parse_args()))))
