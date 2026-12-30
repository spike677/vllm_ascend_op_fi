"""Static, local precision configuration and one boot-specific authority."""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import secrets
import stat
from hashlib import sha256


def check(ok, code):
    if not ok:
        raise ValueError('PRECISION_' + code)


@dataclass(frozen=True, slots=True)
class Config:
    manifest: Path
    digest: str
    profile: str
    socket: Path
    permit: tuple

    @property
    def current(self):
        return self.socket.with_name('.' + self.socket.name + '.run')

    def directory(self):
        epoch = self.current.read_text(encoding='ascii')
        check(len(epoch) == 32 and all(c in '0123456789abcdef' for c in epoch), 'RUN')
        return self.socket.parent / epoch


@lru_cache(maxsize=4)
def _load(path):
    from ..service_model_manifest import _unique, _digest, _name
    check(path.is_absolute() and path.resolve() == path and path.is_file(), 'CONFIG_PATH')
    node = path.stat()
    check(node.st_size <= 65536 and (os.name == 'nt' or
          node.st_uid in (0, os.geteuid()) and not node.st_mode & 0o022), 'CONFIG_OWNER')
    doc = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    check(type(doc) is dict and {'model', 'model_sha256'} <= doc.keys() <=
          {'model', 'model_sha256', 'socket', 'permit'} and _digest(doc['model_sha256']), 'CONFIG')
    manifest = (path.parent / doc['model']).resolve(strict=True)
    check(manifest.is_file() and manifest.stat().st_size <= 1048576, 'MODEL')
    with manifest.open('rb') as source:
        raw = source.read(1048577)
    check(0 < len(raw) <= 1048576 and sha256(raw).hexdigest() == doc['model_sha256'], 'MODEL_DIGEST')
    profile = json.loads(raw, object_pairs_hook=_unique)['profile']
    check(_name(profile), 'PROFILE')
    socket = path.parent / doc.get('socket', 'precision/control.sock')
    check(socket.is_absolute() and socket.resolve() == socket and socket.name and
          (os.name == 'nt' or len(os.fsencode(socket)) < 108), 'SOCKET_PATH')
    names = doc.get('permit', [])
    check(type(names) is list and all(type(n) is str and n for n in names)
          and len(set(names)) == len(names), 'PERMIT')
    return Config(manifest, doc['model_sha256'], profile, socket, tuple(names))


@lru_cache(maxsize=4)
def _default(home):
    if home == '~':
        return None
    path = Path(home) / '.config/dcat/accuracy_injection_precision.json'
    return _load(path) if path.exists() else None


def settings():
    override = os.environ.get('DCAT_CONFIG')
    return _load(Path(override).expanduser()) if override is not None else _default(os.path.expanduser('~'))


def begin(config):
    from dcatpfi_tools.service_socket import address
    config.socket.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    address()
    epoch = secrets.token_hex(16)
    folder = config.socket.parent / epoch
    folder.mkdir(mode=0o700)
    (folder / 'lease').touch(mode=0o600)
    # A concurrent frontend may never overwrite another controller's owner.
    with config.current.open('x', encoding='ascii') as f:
        f.write(epoch)
    return epoch


def finish(config, epoch):
    if config.current.is_file() and config.directory().name == epoch:
        config.current.unlink()


def sampling_family():
    """Prefer the boot's measured reader. Offline export only describes the static plan."""
    from ..service_model_manifest import service
    from .adapters import sampling_key
    cfg, active = settings(), service()
    rule=active.roles['roles']['sampler']
    choices=(rule or {}).get('adapters',['categorical'])
    if cfg.current.is_file():
        file = cfg.directory() / 'sampling'
        if file.is_file():
            branch = file.read_text(encoding='ascii')
            check(branch in choices, 'SAMPLING_BRANCH')
            return sampling_key(branch)
    if active.release.family=='dense':
        return sampling_key(choices[0])
    keys = {sampling_key(branch) for branch in choices}
    return active.release.family if len(keys) > 1 else keys.pop()


def publish(config, discovery, records, names):
    from dcatpfi_tools.b3_public_names import service_public_names
    from ..service_catalogue import SAMPLING_NAME
    from .adapters import sampling_key
    from .topology import pcp_size,restore_rule
    from ..service_model_manifest import service
    from ..service_catalogue import PCP_NAME
    cp=pcp_size()
    if cp>1:
        with (config.directory()/'pcp_size').open('x',encoding='ascii') as stream:
            stream.write(str(cp))
    if SAMPLING_NAME in names:
        entries = [row['sites'][SAMPLING_NAME] for row in records]
        if any(s.get('branch') for s in entries):
            branch = entries[0].get('branch')
            check(branch and all(s.get('branch') == branch and
                  s['dispatch']['model'] == sampling_key(branch) for s in entries), 'SAMPLING_GROUP')
            with (config.directory() / 'sampling').open('x', encoding='ascii') as stream:
                stream.write(branch)
    table = {k: v['internal_name'] for k, v in
             service_public_names(model=sampling_family()).items() if v['internal_name'] in names}
    # A single allowlist may be shared across the two disjoint deployment
    # modes. A grant still requires this boot's complete per-rank witnesses.
    inactive=set()
    if config.permit:
        doc=service().release.native_document
        if cp>1:
            from .declarations import catalogue
            state=catalogue(doc)
            inactive={k for k,v in service_public_names(model=sampling_family()).items()
                      if state.get(v['internal_name'],{}).get('status')=='candidate'}
        elif restore_rule(doc) is not None:
            inactive={'pcp.restore_padding'}
    check(set(config.permit) <= set(table)|inactive, 'PERMIT_NAME')
    targets = {}
    from ..service_catalogue import ALIAS_NAME
    deferred = False
    for key in config.permit:
        if key not in table:
            continue
        name = table[key]
        found = {str(row['rank']): row['sites'][name] for row in records}
        check(set(found) == set(discovery.boots), 'GROUP')
        if name == ALIAS_NAME and all(site.get('reason') == 'ValueError ALIAS_LAUNCHER_NOT_LOADED'
                                     for site in found.values()):
            deferred = True
        if all(site.get('witness') and site.get('reason', '').endswith(' SERVICE_READ_ONLY')
               for site in found.values()):
            targets[name] = {rank: site['witness'] for rank, site in found.items()}
    doc = dict(scope='isolated-development', expires=None,
               boots=discovery.boots, targets=targets)
    file = config.directory() / 'permit.json'
    with file.open('x', encoding='utf-8') as stream:
        json.dump(doc, stream, sort_keys=True)
    file.chmod(stat.S_IRUSR)
    if deferred:
        from hashlib import sha256
        with (file.parent / 'cold').open('x', encoding='ascii') as marker:
            marker.write(sha256(file.read_bytes()).hexdigest())


def complete_deferred(cfg, boots, rows):
    """Bind the lazy GDN reader once after native warmup, never renew a refused grant."""
    from hashlib import sha256
    from ..service_catalogue import ALIAS_NAME
    directory = cfg.directory()
    marker, dest = directory / 'cold', directory / 'alias.json'
    if not marker.is_file() or dest.exists() or 'attention.alias_write_loss' not in cfg.permit:
        return False
    sites = {str(row['rank']): row['sites'][ALIAS_NAME] for row in rows}
    if not (len(sites) == len(rows) == len(boots) and sites.keys() == boots.keys()
            and all(row.get('boot') == boots[str(row['rank'])] for row in rows)
            and all(s.get('reason') == 'ValueError SERVICE_TRIAL_TARGET' and s.get('witness')
                    for s in sites.values())):
        return False
    raw = (directory / 'permit.json').read_bytes()
    check(marker.read_text(encoding='ascii') == sha256(raw).hexdigest(), 'COLD_PERMIT_DRIFT')
    original = json.loads(raw)
    check(original['boots'] == boots and ALIAS_NAME not in original['targets']
          and original['expires'] is None, 'COLD_PERMIT')
    original['targets'] = {ALIAS_NAME: {rank: s['witness'] for rank, s in sites.items()}}
    with dest.open('x', encoding='utf8') as stream:
        json.dump(original, stream, sort_keys=True)
    dest.chmod(stat.S_IRUSR)
    return True
