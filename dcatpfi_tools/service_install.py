"""File ownership for installed deployments. Old field environments stay separate."""
import base64
import hashlib
import importlib.metadata as md
from pathlib import Path
import sys

ROOTS = ('fault_injection', 'dcatpfi_tools')
WITNESS = 'demoncat/runtime/vllm_ascend/worker_extension/'


def check_owners():
    if any(next(iter(md.distributions(name=name)), None) is not None
           for name in ('dcatpfi-b3-candidate', 'dcatpfi-d032-trial', 'dcatpfi-field')):
        raise ValueError('SERVICE_OVERLAY_PRESENT')
    versions = list(md.distributions(name='demoncatpfi'))
    unique = {(str(Path(d.locate_file('')).resolve()), d.version): d for d in versions}
    if len(unique) != 1:
        raise ValueError('SERVICE_DISTRIBUTION_COUNT')
    return next(iter(unique.values()))


def installed_files():
    dist = check_owners()
    root = Path(dist.locate_file('')).resolve()
    files = {}
    for item in dist.files or ():
        rel = item.as_posix()
        if item.suffix != '.py' or not (item.parts[0] in ROOTS or rel.startswith(WITNESS)):
            continue
        path = Path(item.locate()).resolve()
        if path.relative_to(root).as_posix() != rel:
            raise ValueError('SERVICE_PATH_DRIFT')
        sha = hashlib.sha256(path.read_bytes())
        check = base64.urlsafe_b64encode(sha.digest()).decode().rstrip('=')
        if not item.hash or item.hash.mode != 'sha256' or item.hash.value != check or rel in files:
            raise ValueError('SERVICE_RECORD')
        files[rel] = sha.hexdigest()
    if WITNESS+'__init__.py' not in files:
        raise ValueError('SERVICE_WORKER_EXTENSION_MISSING')
    for package in (*ROOTS, WITNESS):
        for path in (root/package).rglob('*.py'):
            if path.relative_to(root).as_posix() not in files:
                raise ValueError('SERVICE_FOREIGN_FILE:'+path.name)
    loaded = {}
    for key, mod in list(sys.modules.items()):
        if key.split('.')[0] in ROOTS or key.startswith(WITNESS.rstrip('/').replace('/', '.')):
            if getattr(mod, '__file__', None):
                relative = Path(mod.__file__).resolve().relative_to(root).as_posix()
                if relative not in files:
                    raise ValueError('SERVICE_SHADOW_IMPORT')
                loaded[relative] = files[relative]
    return dict(root=str(root), version=dist.version, loaded=loaded,
                sha256=hashlib.sha256(repr(sorted(files.items())).encode()).hexdigest())
