"""Extra read-only inventory, run in pinned offline containers without devices."""
from pathlib import Path
from hashlib import sha256
import base64
import gzip
import json
import os
import sys

WORKSPACE = ('/vllm-workspace/vllm-ascend', '/vllm-workspace/vllm')
EXTENSIONS = {'.cpp', '.cc', '.c', '.cxx', '.cu', '.cuh', '.asc'}
CODE = EXTENSIONS | {'.h', '.hpp', '.py', '.inl'}


def inspect():
    if list(Path('/dev').glob('davinci*')):
        raise RuntimeError('DEVICE_PRESENT')
    site = next(Path(x) for x in sys.path if x.endswith('site-packages'))
    roots = [Path(x) for x in WORKSPACE] + [site / x for x in
             ('torch_npu', 'cann_ops_transformer', 'cann_ops_adv', 'cann_ops_math', 'cann_ops_nn')]
    toolkit = Path('/usr/local/Ascend/ascend-toolkit/latest')
    if toolkit.is_dir():
        roots += list((toolkit/'python/site-packages').glob('cann_ops*'))
        roots += [toolkit/'include/hccl']
    roots = list(dict.fromkeys(p.resolve() for p in roots if p.is_dir()))
    records, links, raw = {}, {}, {}
    for base in roots:
        for here, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in ('.git', '__pycache__'))
            for name in dirs + sorted(files):
                path = Path(here)/name
                custom = '_cann_ops_custom' in path.parts
                if path.is_symlink():
                    try:
                        dest = path.resolve(strict=True)
                    except (OSError, RuntimeError):
                        links[str(path)] = dict(unresolved=True)
                        continue
                    inside = any(dest.is_relative_to(root) for root in roots)
                    links[str(path)] = dict(target=str(dest), covered=inside, directory=dest.is_dir())
                    if not inside:
                        continue
                if not path.is_file() or not (path.suffix in EXTENSIONS or custom or
                        ('csrc' in path.parts and path.suffix in CODE)):
                    continue
                real = path.resolve(strict=True)
                if str(real) in records:
                    continue
                with real.open('rb') as f:
                    digest = sha256()
                    for chunk in iter(lambda: f.read(1<<20), b''):
                        digest.update(chunk)
                records[str(real)] = digest.hexdigest()
                if (real.suffix in CODE and real.stat().st_size < 2<<20 and
                        ('vllm-ascend' in real.parts or 'cann_ops_transformer' in real.parts)):
                    raw[str(real)] = base64.b64encode(real.read_bytes()).decode()
    payload = dict(roots=list(map(str, roots)), links=links, hashes=records,
                   source=raw, devices_used=False, qualification_granted=False)
    sys.stdout.buffer.write(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0))


if __name__ == '__main__':
    inspect()
