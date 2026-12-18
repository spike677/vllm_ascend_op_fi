"""Check offline clean installation, upgrade and rollback in a disposable interpreter.

Do not load a vLLM plugin, import a server, or contact an existing service.
The previous wheel is staged for upgrade and rollback only.
"""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv
import zipfile


def need(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


PLATFORMS = ('dcatpfi_tools', 'fault_injection', 'demoncat', 'engineering_closure', 'native_execution_strategy')


def contents(wheel):
    with zipfile.ZipFile(wheel) as z:
        files = {name: digest(z.read(name)) for name in z.namelist()
                 if '.dist-info/' not in name}
        need(len(z.namelist()) == len(set(z.namelist())), 'DUPLICATE_MEMBER')
    need(files and all(k.split('/')[0] in PLATFORMS
                       and '..' not in k.split('/') for k in files), 'UNEXPECTED_PAYLOAD')
    return files


def probe():
    """Run through -I with only the installed release on the module search path."""
    import sysconfig
    base = Path(sys.prefix).resolve()
    need(sys.prefix != sys.base_prefix and sys.flags.isolated, 'NOT_ISOLATED')
    root = Path(sysconfig.get_path('purelib')).resolve()
    need(root.is_relative_to(base), 'FOREIGN_ROOT')
    dists = list(metadata.distributions(name='demoncatpfi'))
    need(len(dists) <= 1, 'MULTIPLE_INSTALLATIONS')
    result = dict(files={}, entries={}, version=None)
    for name in PLATFORMS:
        for path in (root / name).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                need(path.resolve().is_relative_to(root), 'SHADOW_FILE')
                result['files'][path.relative_to(root).as_posix()] = digest(path.read_bytes())
    if dists:
        dist = dists[0]
        need(root == Path(dist.locate_file('')).resolve(), 'OTHER_DISTRIBUTION')
        result.update(version=dist.version, entries={k.group+'/'+k.name:k.value for k in dist.entry_points})
        need(len(result['entries']) == len(dist.entry_points), 'DUPLICATE_ENTRY')
        if 'dcatpfi_tools/service_install.py' in result['files']:
            from dcatpfi_tools.service_install import installed_files
            info = installed_files()
            need(info['version'] == dist.version and Path(info['root']) == root, 'MIXED_VERSION')
            result['implementation'] = info['sha256']
        if 'console_scripts/dcat' in result['entries'] and 'console_scripts/dcatpfi-service' not in result['entries']:
            from dcatpfi_tools import position_diagnostics, position_view
            from fault_injection.b3.service_catalogue import CONTRACTS
            from dcatpfi_tools.b3_public_names import service_public_names
            result['names'] = sorted(name for name, definition in service_public_names().items()
                                     if definition['internal_name'] in CONTRACTS)
            need(len(result['names']) == len(CONTRACTS), 'NAME_DRIFT')
    need('dcatpfi_tools.service_native' not in sys.modules, 'PLUGIN_LOADED')
    print(json.dumps(result, sort_keys=True))


def exercise(current, previous, *, overlay=None):
    env = {k:v for k,v in os.environ.items()
           if not k.upper().startswith(('PYTHON','PIP_','DCAT','VLLM','VIRTUAL_ENV'))}
    env.update(PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1', PYTHONDONTWRITEBYTECODE='1')
    new, old = (contents(path) for path in (current, previous))
    report = dict(current=digest(current.read_bytes()), previous=digest(previous.read_bytes()),
                  verifier=digest(Path(__file__).read_bytes()), checks=[], devices_used=False,
                  qualification_granted=False, historical_launcher_invoked=False,
                  added=sorted(new.keys()-old.keys()), removed=sorted(old.keys()-new.keys()),
                  changed=sorted(k for k in new.keys() & old.keys() if new[k] != old[k]))
    with tempfile.TemporaryDirectory(prefix='dcat-check-') as tmp:
        home = Path(tmp).resolve()
        need(not home.is_relative_to(Path(__file__).resolve().parents[2]), 'INSIDE_REPOSITORY')
        target = home / 'instance'
        venv.EnvBuilder(with_pip=False).create(target)
        windows = os.name == 'nt'
        bin_dir = target / ('Scripts' if windows else 'bin')
        ext = '.exe' if windows else ''
        python = bin_dir / ('python'+ext)
        need(python.is_file() and (target/'pyvenv.cfg').is_file(), 'VENV')

        def run(args, status=0, **options):
            proc = subprocess.run(args, cwd=home, env=dict(env, **options),
                                  capture_output=True, timeout=120)
            if proc.returncode != status:
                raise ValueError(f'COMMAND {args[0].name} exit {proc.returncode}: '
                                 + proc.stderr.decode(errors='replace')[-640:])
            return proc

        def pip(*args):
            run([Path(sys.executable), '-B', '-I', '-m', 'pip', '--python', python,
                 '--disable-pip-version-check', *args])

        def install(path):
            pip('install', '--no-deps', '--no-index', '--no-cache-dir', '--no-compile', path)

        def launcher(name):
            return bin_dir / (name+ext)

        def observe(stage, expected):
            state = json.loads(run([python, '-B', '-I', Path(__file__).resolve(), '--probe']).stdout)
            need(state.pop('files') == expected, 'INVENTORY:'+stage)
            actual = {k.split('/', 1)[1] for k in state['entries'] if k.startswith('console_scripts/')}
            for name in ('dcat', 'dcatpfi-registry', 'dcatpfi-service', 'dcat-compat', 'dcatpfi-host',
                         'dcatpfi-product', 'dcat-b3', 'dcatpfi-b3-registry', 'dcatpfi-b3-serve', 'dcatpfi-b3-effect'):
                need(launcher(name).is_file() == (name in actual), 'SCRIPT:'+stage+':'+name)
            if expected is new:
                need(state['entries'] == {
                    'console_scripts/dcat':'dcatpfi_tools.service_entry:dcat',
                    'console_scripts/dcatpfi-registry':'dcatpfi_tools.service_entry:registry'},
                    'ENTRY_SET:'+stage)
                run([launcher('dcat'), '--help'])
                run([launcher('dcatpfi-registry'), '--help'])
                target = home / (stage+'.cfe')
                template = json.loads(run([launcher('dcatpfi-registry'), 'export-cfe',
                                          '--output', target]).stdout)
                names = state.pop('names')
                data = target.read_text(encoding='utf-8')
                need(len(names) == template['recipes'] > 0 and not template['qualification_granted']
                     and sorted(s[12:] for s in data.splitlines() if s.startswith('mechanism = ')) == names,
                     'CFE_NAMES')
                for verb in ('enable', 'status', 'disable'):
                    need(data.count('dcatpfi-registry '+verb+' #mechanism#') == len(names), 'CFE_COMMAND')
                for name in ('dcat', 'dcatpfi-registry'):
                    result = run([launcher(name), 'list'], 4, DCAT_CAPABILITY_DEPLOYMENT='legacy')
                    need(result.stderr.strip() == b'SERVICE_LEGACY_DEPLOYMENT', 'UNSAFE_OVERLAY')
                state.update(recipes=len(names), cfe=digest(target.read_bytes()),
                             cli_help=True, legacy_denied_by_both=True)
            if not expected:
                need(not state['version'] and not state['entries'], 'LEFTOVERS')
            report['checks'].append(dict(stage=stage, files=len(expected), **state))
            return state

        observe('empty', {})
        install(current)
        clean = observe('clean', new)
        pip('uninstall', '-y', 'demoncatpfi')
        observe('uninstalled', {})
        install(previous)
        previous_state = observe('prior', old)
        install(current)
        need(clean == observe('upgrade', new), 'UPGRADE_DRIFT')
        if overlay is not None:
            # Reproduce stale legacy files in this disposable environment only.
            report['residue'] = dict(sha256=digest(overlay.read_bytes()), entries={})
            install(overlay)
            for name in ('dcat', 'dcatpfi-registry'):
                rejected = run([launcher(name), 'list'], 4)
                need(not rejected.stdout and rejected.stderr.strip()==b'SERVICE_OVERLAY_PRESENT',
                     'OVERLAY_NOT_REJECTED:'+name)
                report['residue']['entries'][name] = dict(code=rejected.returncode,
                                                          reason=rejected.stderr.decode().strip())
            pip('uninstall','-y','dcatpfi-b3-candidate')
            pip('install','--no-index','--no-compile','--no-cache-dir','--no-deps','--force-reinstall',current)
            need(clean == observe('reinstalled',new), 'REINSTALL_DRIFT')
        install(previous)
        need(previous_state == observe('rollback', old), 'ROLLBACK_DRIFT')
        pip('uninstall', '-y', 'demoncatpfi')
        observe('removed', {})
    return report


if __name__ == '__main__':
    if sys.argv[1:] == ['--probe']:
        probe()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('current', type=Path)
        parser.add_argument('previous', type=Path)
        args = parser.parse_args()
        print(json.dumps(exercise(args.current.resolve(strict=True), args.previous.resolve(strict=True)),
                         sort_keys=True, indent=2))
