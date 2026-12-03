"""Verify final smoke actually imports installed wheels, on Host and Workers."""
import hashlib
import importlib
import os
import sys
from pathlib import Path

SITE=Path('/opt/dcat-rf')
PREFIXES=('demoncat','fault_injection','dcatpfi_tools','demoncat_fault39','fault39')


def observe(rank=None):
    for name in ('demoncat.runtime.vllm_ascend.worker_extension.product_host',
                 'fault_injection.product_contract','dcatpfi_tools.registry'):
        importlib.import_module(name)
    origins={}
    for name,module in sorted(sys.modules.copy().items()):
        if not any(name==p or name.startswith(p+'.') for p in PREFIXES):continue
        file=getattr(module,'__file__',None)
        if file is None:continue
        path=Path(file).resolve()
        if not path.is_relative_to(SITE):raise ValueError('INSTALLED_WHEEL_IMPORT_SHADOWED:'+name+':'+str(path))
        origins[name]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if not origins:raise ValueError('INSTALLED_WHEEL_ORIGINS_EMPTY')
    return dict(rank=rank,pid=os.getpid(),site=str(SITE),origins=origins,status='INSTALLED_WHEEL_IMPORTS_PROVEN')


def candidate_files(repo,candidate,provenance):
    import json
    candidate=Path(candidate);record=json.loads((candidate/'candidate-manifest.json').read_bytes())
    if record['source_commit']!=provenance['source_commit']:raise ValueError('INSTALLED_CANDIDATE_RELEASE_MISMATCH')
    result={}
    for item in record['files']:
        path=candidate/item['path']
        if not path.resolve().is_relative_to(candidate.resolve()) or path.is_symlink():raise ValueError('INSTALLED_CANDIDATE_PATH_OUTSIDE_ROOT')
        raw=path.read_bytes()
        if len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['sha256']:
            raise ValueError('INSTALLED_CANDIDATE_ARTIFACT_SHA_MISMATCH')
        result['installed-candidate/'+item['path']]=raw
    for name in ('candidate-manifest.json','source-manifest.json'):
        result['installed-candidate/'+name]=(candidate/name).read_bytes()
    wheels=[n for n in result if n.startswith('installed-candidate/wheels/') and n.endswith('.whl')]
    if len(wheels)!=3:raise ValueError('INSTALLED_CANDIDATE_THREE_WHEELS_REQUIRED')
    return result
