"""Deployment-owned routing, never an authority or qualification grant.

The host publishes only after its private sockets are ready. CLI lookup checks
process generation and socket identity; no shell environment selects a service.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import uuid

from .records import Refusal

INDEX = Path('/run/dcatpfi/current/index.json')
SCHEMA = 'demoncat.service_index.v1'
MAX_BYTES = 1024 * 1024


def process_identity(pid):
    if type(pid) is not int or pid <= 0:
        raise Refusal('SERVICE_INDEX_PID_INVALID', 5)
    try:
        raw = Path('/proc', str(pid), 'stat').read_text()
        # comm can contain spaces and parentheses; fields after its last ')'
        # start at field 3. starttime is field 22.
        fields = raw[raw.rfind(')') + 2:].split()
        if fields[0] == 'Z':
            raise ValueError('zombie')
        return dict(pid=pid, start_ticks=fields[19],
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except (OSError, ValueError, IndexError) as error:
        raise Refusal('SERVICE_INDEX_STALE_PROCESS', 5) from error


def private_path(path, *, socket=False):
    path = Path(path)
    if not path.is_absolute() or any(p.is_symlink() for p in (path, *path.parents)):
        raise Refusal('SERVICE_INDEX_PATH_UNTRUSTED', 5)
    try:
        info = path.lstat()
    except OSError as error:
        raise Refusal('SERVICE_INDEX_SOCKET_MISSING' if socket else 'SERVICE_INDEX_FILE_MISSING', 5) from error
    expected = stat.S_ISSOCK if socket else stat.S_ISREG
    if not expected(info.st_mode) or info.st_mode & 0o022 or info.st_uid != os.geteuid():
        raise Refusal('SERVICE_INDEX_PERMISSION_OR_TYPE_INVALID', 5)
    return dict(path=str(path), inode=info.st_ino, device=info.st_dev, uid=info.st_uid)


def _parent(path):
    parent = path.parent
    if any(p.is_symlink() for p in (parent, *parent.parents)):
        raise Refusal('SERVICE_INDEX_PATH_UNTRUSTED', 5)
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = parent.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise Refusal('SERVICE_INDEX_DIRECTORY_UNTRUSTED', 5)


def read(path=INDEX):
    path = Path(path)
    private_path(path)
    with path.open('rb') as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise Refusal('SERVICE_INDEX_TOO_LARGE', 5)
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError) as error:
        raise Refusal('SERVICE_INDEX_SCHEMA_INVALID', 5) from error
    if type(value) is not dict or value.get('schema') != SCHEMA or type(value.get('services')) is not list:
        raise Refusal('SERVICE_INDEX_SCHEMA_INVALID', 5)
    if len(value['services']) != 1:
        raise Refusal('MULTIPLE_ACTIVE_SERVICES' if value['services'] else 'NO_ACTIVE_SERVICE', 5)
    service = value['services'][0]
    if (type(service) is not dict or type(service.get('process')) is not dict
            or 'pid' not in service['process'] or type(service.get('service_id')) is not str
            or type(service.get('l3_registry')) is not dict
            or set(service['l3_registry']) != {'path', 'sha256'}
            or type(service.get('endpoints', {})) is not dict):
        raise Refusal('SERVICE_INDEX_SCHEMA_INVALID', 5)
    if process_identity(service['process']['pid']) != service['process']:
        raise Refusal('SERVICE_INDEX_STALE_PROCESS', 5)
    if (type(service.get('mechanisms')) is not dict or not service['mechanisms']
            or any(type(n) is not str or not n for n in service['mechanisms'])):
        raise Refusal('SERVICE_INDEX_MECHANISMS_REQUIRED', 5)
    for record in (*service['mechanisms'].values(), *service.get('endpoints', {}).values()):
        if type(record) is not dict or set(record) != {'path', 'inode', 'device', 'uid'} or type(record['path']) is not str:
            raise Refusal('SERVICE_INDEX_SCHEMA_INVALID', 5)
    return service


def resolve(mechanism=None, *, path=INDEX, endpoint=None):
    service = read(path)
    if mechanism is not None and mechanism not in service['mechanisms']:
        raise Refusal('SERVICE_INDEX_MECHANISM_UNKNOWN:' + str(mechanism), 4)
    if endpoint:
        record = service.get('endpoints', {}).get(endpoint)
        if record is None:
            raise Refusal('SERVICE_INDEX_ENDPOINT_MISSING:' + endpoint, 5)
    else:
        name = mechanism or next(iter(service['mechanisms']))
        record = service['mechanisms'].get(name)
        if record is None:
            raise Refusal('SERVICE_INDEX_MECHANISM_UNKNOWN:' + str(name), 4)
    actual = private_path(record['path'], socket=True)
    if actual != record:
        raise Refusal('SERVICE_INDEX_STALE_SOCKET', 5)
    registry = service['l3_registry']
    private_path(registry['path'])
    if hashlib.sha256(Path(registry['path']).read_bytes()).hexdigest() != registry['sha256']:
        raise Refusal('SERVICE_INDEX_L3_CHANGED', 5)
    return dict(service=service, socket=record['path'], l3_registry=registry['path'])


def publish(mechanisms, l3_registry, *, endpoints=None, path=INDEX):
    """Called by the trusted host, with its own PID and ready private sockets."""
    import fcntl
    path = Path(path)
    _parent(path)
    lockpath = path.with_suffix('.lock')
    flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(lockpath, flags, 0o600), 'w') as lock:
        private_path(lockpath)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            # Never silently replace an expired or still-live route.
            read(path)
            raise Refusal('MULTIPLE_ACTIVE_SERVICES', 5)
        registry = Path(l3_registry)
        private_path(registry)
        if type(mechanisms) is not dict or not mechanisms or any(type(n) is not str or not n for n in mechanisms):
            raise Refusal('SERVICE_INDEX_MECHANISMS_REQUIRED', 5)
        record = dict(service_id=uuid.uuid4().hex, process=process_identity(os.getpid()),
                      mechanisms={n: private_path(p, socket=True) for n, p in mechanisms.items()},
                      endpoints={n: private_path(p, socket=True) for n, p in (endpoints or {}).items()},
                      l3_registry=dict(path=str(registry), sha256=hashlib.sha256(registry.read_bytes()).hexdigest()))
        raw = (json.dumps(dict(schema=SCHEMA, services=[record]), sort_keys=True) + '\n').encode()
        if len(raw) > MAX_BYTES:
            raise Refusal('SERVICE_INDEX_TOO_LARGE', 5)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.index-')
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(raw); stream.flush(); os.fsync(stream.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return record['service_id']


def unpublish(service_id, *, path=INDEX):
    """Remove only this host generation's route after shutdown; retain others."""
    import fcntl
    path = Path(path)
    if not path.exists():
        return
    private_path(path)
    lockpath = path.with_suffix('.lock')
    private_path(lockpath)
    with os.fdopen(os.open(lockpath, os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)), 'r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = read(path)
        if record.get('service_id') != service_id or record.get('process') != process_identity(os.getpid()):
            raise Refusal('SERVICE_INDEX_OWNER_MISMATCH', 5)
        path.unlink()
