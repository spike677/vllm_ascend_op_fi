"""Materialize only sealed source members for independent local review."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile


def extract(candidate):
    candidate = Path(candidate).resolve()
    identity = json.loads((candidate / 'prepare.json').read_bytes())
    archive = candidate / 'input.tar.gz'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == identity['archive_sha256']
    manifest = candidate / 'source-manifest.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == identity['source_manifest_sha256']
    expected = json.loads(manifest.read_bytes())
    with tarfile.open(archive, 'r:gz') as stream:
        for relative, digest in expected.items():
            target = (candidate / 'source' / relative).resolve()
            assert target.is_relative_to(candidate / 'source')
            member = stream.getmember('source/' + relative)
            assert member.isfile(), relative
            data = stream.extractfile(member).read()
            assert hashlib.sha256(data).hexdigest() == digest, relative
            if target.exists():
                assert target.read_bytes() == data, relative
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    print(json.dumps(dict(status='PASSED', files=len(expected), source_manifest_sha256=identity['source_manifest_sha256'])))


if __name__ == '__main__':
    extract(sys.argv[1])
