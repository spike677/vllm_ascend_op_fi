"""Read installed Python sources without imports, model construction or devices."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile


def capture(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / 'source.tar.gz').exists(), 'SOURCE_CAPTURE_ALREADY_EXISTS'
    packages = {
        'vllm': Path('/vllm-workspace/vllm/vllm'),
        'vllm_ascend': Path('/vllm-workspace/vllm-ascend/vllm_ascend'),
    }
    files = {}
    with tarfile.open(output / 'source.tar.gz', 'w:gz') as archive:
        for package, root in packages.items():
            assert root.is_dir(), 'INSTALLED_SOURCE_ROOT_ABSENT:' + str(root)
            for path in sorted(root.rglob('*.py')):
                if path.is_symlink():
                    continue
                data = path.read_bytes()
                relative = package + '/' + path.relative_to(root).as_posix()
                files[relative] = dict(installed_path=str(path), bytes=len(data),
                                       sha256=hashlib.sha256(data).hexdigest())
                member = tarfile.TarInfo(relative)
                member.size = len(data)
                member.mode = 0o444
                archive.addfile(member, io.BytesIO(data))
    manifest = dict(scope='Installed Python source only; no imports, model weights or devices.',
                    files=files, source_archive_sha256=hashlib.sha256((output / 'source.tar.gz').read_bytes()).hexdigest())
    raw = (json.dumps(manifest, sort_keys=True, indent=2) + '\n').encode()
    (output / 'manifest.json').write_bytes(raw)
    return dict(files=len(files), bytes=sum(f['bytes'] for f in files.values()),
                archive_bytes=(output / 'source.tar.gz').stat().st_size,
                archive_sha256=manifest['source_archive_sha256'],
                manifest_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    print(json.dumps(capture(sys.argv[1])))
