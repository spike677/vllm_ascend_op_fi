"""Separate installed implementation identity from per-window test provenance."""
import hashlib
from pathlib import Path
from .records import canonical, hexsha

PRODUCT_ROOTS=('src','fault_injection','fault39','dcatpfi_tools',
               'native_execution_strategy','engineering_closure')
TOOL_ROOTS=('experiments','tests','tools')
METADATA=('pyproject.toml','src/pyproject.toml','fault39/pyproject.toml')
SOURCE_SUFFIXES={'.py','.pyi','.json','.toml','.cpp','.c','.h','.hpp','.inc','.sh','.yaml','.yml','.md','.txt'}
TOOL_SUFFIXES={'.py','.pyi','.cpp','.c','.h','.hpp','.inc','.sh'}
EXCLUDED={'__pycache__','.pytest_cache','.git','.venv','build','dist','evidence','node_modules'}
NATIVE_ROLES={'postwrite','hccl_quant','hccl_observe'}


def inventory(repo,roots,suffixes):
    repo=Path(repo).resolve();files={}
    for folder in roots:
        for p in sorted((repo/folder).rglob('*')):
            rel=p.relative_to(repo)
            if any(part in EXCLUDED or part.endswith('.egg-info') for part in rel.parts):continue
            if not p.is_file() or p.suffix not in suffixes:continue
            if p.is_symlink() or not p.resolve().is_relative_to(repo):
                raise ValueError('IDENTITY_SOURCE_OUTSIDE_REPOSITORY:'+rel.as_posix())
            raw=p.read_bytes();files[rel.as_posix()]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return files


def implementation_manifest(repo,native_paths,*,installed_sources=()):
    """All product source/data, package metadata and the actual three binaries.

    Extra installed packages are included explicitly in PRODUCT_ROOTS. Installation
    checking must pass its source paths here; a path outside the inventory fails.
    Native identities come from bytes, never a supplied SHA or an ambient library.
    """
    repo=Path(repo).resolve();files=inventory(repo,PRODUCT_ROOTS,SOURCE_SUFFIXES)
    for name in METADATA:
        p=repo/name
        if not p.is_file() or p.is_symlink():raise ValueError('PACKAGING_METADATA_REQUIRED:'+name)
        raw=p.read_bytes();files[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    missing=set(installed_sources)-files.keys()
    if missing:raise ValueError('INSTALLED_SOURCE_OUTSIDE_IMPLEMENTATION:'+repr(sorted(missing)))
    if set(native_paths)!=NATIVE_ROLES:raise ValueError('ALL_THREE_NATIVE_BINARIES_REQUIRED')
    native={}
    for role,path in sorted(native_paths.items()):
        p=Path(path)
        if not p.is_file() or p.is_symlink():raise ValueError('NATIVE_BINARY_REQUIRED:'+role)
        raw=p.read_bytes()
        if not raw.startswith(b'\x7fELF'):raise ValueError('NATIVE_ELF_REQUIRED:'+role)
        native[role]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return dict(schema='dcat.frozen.implementation.v1',files=dict(sorted(files.items())),native=native)


def tool_manifest(repo):
    # tools/ holds non-installed collectors and compatibility imports. The
    # installable reviewers in dcatpfi_tools/ remain product code, not tools.
    return dict(schema='dcat.window.tools.v1',files=inventory(repo,TOOL_ROOTS,TOOL_SUFFIXES))


def digest(manifest):return hashlib.sha256(canonical(manifest)).hexdigest()


def verify_manifest(manifest,expected,*,schema):
    if manifest.get('schema')!=schema or not hexsha(expected) or digest(manifest)!=expected:
        raise ValueError('FROZEN_MANIFEST_IDENTITY_MISMATCH')
    if not manifest.get('files'):raise ValueError('EMPTY_FROZEN_MANIFEST')
    for entry in list(manifest['files'].values())+list(manifest.get('native',{}).values()):
        if type(entry.get('bytes')) is not int or entry['bytes']<0 or not hexsha(entry.get('sha256')):
            raise ValueError('FROZEN_MANIFEST_ENTRY_INVALID')
    if schema=='dcat.frozen.implementation.v1' and (
            set(manifest.get('native',{}))!=NATIVE_ROLES or not set(METADATA)<=manifest['files'].keys()):
        raise ValueError('INCOMPLETE_FROZEN_IMPLEMENTATION')
    return True
