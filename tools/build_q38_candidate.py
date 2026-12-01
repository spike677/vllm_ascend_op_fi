"""Build an install-test candidate from Git; never declares P4/P5 acceptance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOTS = ('src/', 'fault_injection/', 'fault39/src/', 'native_execution_strategy/',
         'engineering_closure/', 'dcatpfi_tools/', 'tools/', 'tests/', 'docs/worker_core_v1/',
         'experiments/worker_core_v11_20261118/', 'experiments/blue_rows14_40_38_20261201/',
         'experiments/blue_rows28_6_8_20261201/', 'experiments/q38_a2_full_20261201/')
EXACT = {'pyproject.toml', 'src/pyproject.toml', 'fault39/pyproject.toml', 'README.md'}
SUFFIXES = {'.py', '.json', '.toml', '.md', '.cpp', '.c', '.h', '.hpp', '.inc', '.sh', '.yaml', '.yml'}


def selected(name):
    parts = Path(name).parts
    return (name in EXACT or name.startswith(ROOTS)) and Path(name).suffix in SUFFIXES \
        and not any(p in ('evidence', '__pycache__', '.pytest_cache') for p in parts)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, data):
    Path(path).write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode())


def build(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('CANDIDATE_OUTPUT_ALREADY_EXISTS')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args])
    commit = git('rev-parse', 'HEAD').decode().strip()
    names = sorted(n for n in git('ls-files', '-z').decode().split('\0') if n and selected(n))
    required = {'dcatpfi_tools/registry.py', 'dcatpfi_tools/product.py', 'dcatpfi_tools/metadata.json',
                'dcatpfi_tools/dcat_compat.py', 'tools/build_q38_candidate.py'}
    if not required.issubset(names):
        raise ValueError('COMMITTED_PRODUCT_TOOLS_REQUIRED')
    for offset in range(0, len(names), 40):
        if subprocess.run(['git', '-C', str(repo), 'diff', '--quiet', commit, '--',
                           *names[offset:offset+40]]).returncode:
            raise ValueError('UNCOMMITTED_CANDIDATE_SOURCE')
    output.mkdir(parents=True)
    wheels = output / 'wheels'; wheels.mkdir()
    with tempfile.TemporaryDirectory(prefix='q38-candidate-') as temp:
        stage = Path(temp)
        records = []
        # One batch avoids hundreds of Git process launches on Windows.
        proc = subprocess.Popen(['git', '-C', str(repo), 'cat-file', '--batch'],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            for name in names:
                proc.stdin.write(('HEAD:' + name + '\n').encode()); proc.stdin.flush()
                header = proc.stdout.readline().decode().strip().split()
                if len(header) != 3 or header[1] != 'blob':
                    raise ValueError('COMMITTED_SOURCE_NOT_BLOB:' + name)
                raw = proc.stdout.read(int(header[2])); proc.stdout.read(1)
                dest = stage / name; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(raw)
                records.append(dict(path=name, bytes=len(raw), sha256=sha(raw)))
        finally:
            proc.stdin.close(); proc.wait(timeout=10)
        write_json(output/'source-manifest.json', dict(source_commit=commit,files=records))
        with zipfile.ZipFile(output/'source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for record in records:
                archive.write(stage/record['path'],record['path'])
        env = dict(os.environ,PIP_NO_INDEX='1',PYTHONDONTWRITEBYTECODE='1')
        for package in (stage, stage/'src', stage/'fault39'):
            subprocess.run([sys.executable,'-c',
                'from setuptools.build_meta import build_wheel; import sys; build_wheel(sys.argv[1])',
                str(wheels)],cwd=package,env=env,check=True)
    if len(list(wheels.glob('*.whl'))) != 3:
        raise ValueError('THREE_WHEELS_REQUIRED')
    artifacts = [dict(path=p.relative_to(output).as_posix(), bytes=p.stat().st_size,
                      sha256=sha(p.read_bytes())) for p in sorted(output.rglob('*')) if p.is_file()]
    write_json(output/'candidate-manifest.json',dict(schema='dcat.q38.install_candidate.v1',
        status='DEVELOPMENT_INSTALL_CANDIDATE_NOT_P5_DELIVERY',source_commit=commit,files=artifacts,
        final_identity_verified=False,qualification_granted=False))
    # The sum list excludes itself. Reports written after build are separate artifacts.
    (output/'SHA256SUMS').write_bytes(''.join(sha(p.read_bytes())+'  '+p.relative_to(output).as_posix()+'\n'
        for p in sorted(output.rglob('*')) if p.is_file()).encode())
    print(json.dumps(dict(source_commit=commit,files=len(names),output=str(output),qualification_granted=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo',default='.')
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    build(args.repo,args.output)
