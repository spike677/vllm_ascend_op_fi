"""Ownership-safe fixed inference socket for the r4 screenshot service."""
import os
from pathlib import Path
from .service_index import _parent, private_path

INFERENCE=Path('/run/dcatpfi/current/inference.sock')

def prepare(path=INFERENCE):
    path=Path(path)
    _parent(path)
    if path.exists() or path.is_symlink():raise ValueError('EXISTING_INFERENCE_SOCKET_PRESERVED')
    return path

def release(identity):
    path=Path(identity['path'])
    if not path.exists():return
    if private_path(path,socket=True)!=identity:raise ValueError('INFERENCE_SOCKET_OWNER_CHANGED')
    path.unlink()
