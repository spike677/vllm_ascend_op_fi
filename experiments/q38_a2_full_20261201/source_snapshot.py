"""Stable executable-source inventory; receipts cannot change implementation identity."""
from pathlib import Path

FOLDERS=('src','fault_injection','tools','dcatpfi_tools','experiments/worker_core_v11_20261118',
 'experiments/blue_rows14_40_38_20261201','experiments/blue_rows28_6_8_20261201','experiments/q38_a2_full_20261201')
SOURCE_SUFFIXES={'.py','.cpp','.c','.h','.hpp','.sh'}
DATA_FILES={'dcatpfi_tools/metadata.json'}


def source_files(repo):
    repo=Path(repo).resolve();files={}
    for folder in FOLDERS:
        for p in (repo/folder).rglob('*'):
            if not p.is_file() or any(x in p.parts for x in ('__pycache__','evidence','.pytest_cache')):continue
            name=p.relative_to(repo).as_posix()
            runtime_data=p.suffix=='.json' and folder in ('src','fault_injection','tools','dcatpfi_tools')
            if p.suffix not in SOURCE_SUFFIXES and not runtime_data:continue
            if p.is_symlink() or not p.resolve().is_relative_to(repo):raise ValueError('SOURCE_OUTSIDE_REPOSITORY:'+name)
            files[name]=p.read_bytes()
    missing=DATA_FILES-files.keys()
    if missing:raise ValueError('REQUIRED_RUNTIME_DATA_MISSING:'+repr(sorted(missing)))
    return dict(sorted(files.items()))
