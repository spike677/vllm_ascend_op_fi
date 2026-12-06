"""Explicit candidate selection for fixed, reviewed acceptance windows."""
from pathlib import Path


def select(base,config):
    name=config.get('candidate_name','full-c22')
    if name not in ('full-c22','full-c23-diag1','full-c23-diag2','full-c23-r1','full-c23-r2','full-c23'):
        raise ValueError('ACCEPTANCE_CANDIDATE_NAME')
    sha=config.get('source_manifest_sha256')
    if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError('ACCEPTANCE_CANDIDATE_SHA')
    parent=(Path(base)/'candidates').resolve();target=(parent/name).resolve()
    if target.parent!=parent:raise ValueError('ACCEPTANCE_CANDIDATE_PATH')
    return target
