"""Opt-in trusted local startup, before any product RPC is accepted.

The deployment pins a private policy file at process launch. The policy cannot
be supplied or changed by an RPC. Integrators may instead register their own
local initializer, preserving their authentication callback.
"""
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import stat

_initializer=None


def register_initializer(callback):
    global _initializer
    if not callable(callback) or _initializer is not None:
        raise ValueError('DEPLOYMENT_INITIALIZER_ALREADY_SET_OR_INVALID')
    _initializer=callback


def read_policy(path, expected_sha256):
    path=Path(path)
    if not path.is_absolute() or any(p.is_symlink() for p in (path,*path.parents)):
        raise ValueError('DEPLOYMENT_POLICY_PATH_UNTRUSTED')
    info=path.stat()
    if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid!=os.geteuid()
            or info.st_size>65536):raise ValueError('DEPLOYMENT_POLICY_PRIVATE_OWNER_REQUIRED')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('DEPLOYMENT_POLICY_SHA_MISMATCH')
    value=json.loads(raw)
    fields={'schema','source','operators','product_operator','persistent_operator','physical_cards','registry'}
    if type(value) is not dict or set(value)!=fields or value['schema']!='demoncat.deployment.policy.v1':
        raise ValueError('DEPLOYMENT_POLICY_SCHEMA')
    from .deployment_authorization import SOURCES
    if value['source'] not in SOURCES:raise ValueError('DEPLOYMENT_POLICY_SOURCE')
    operators=value['operators']
    if (type(operators) is not dict or not operators
            or any(type(k) is not str or not k or type(v) is not list or not v
                   or any(type(a) is not str or not a or '*' in a for a in v) for k,v in operators.items())
            or any(value[k] not in operators for k in ('product_operator','persistent_operator'))):
        raise ValueError('DEPLOYMENT_EXPLICIT_OPERATOR_ACTIONS_REQUIRED')
    cards=value['physical_cards']
    if type(cards) is not list or not cards or len(set(cards))!=len(cards) or any(type(c) is not int or c<0 for c in cards):
        raise ValueError('DEPLOYMENT_EXPLICIT_DISTINCT_PHYSICAL_CARDS_REQUIRED')
    registry=value['registry']
    if type(registry) is not dict or set(registry)!={'path','expected_sha256','native_paths'}:
        raise ValueError('DEPLOYMENT_PINNED_REGISTRY_REQUIRED')
    return value


def live_host(worker, cards):
    import subprocess
    from fault_injection.environment import _live_soc
    soc,source=_live_soc()
    if source!='INITIALIZED_TORCH_NPU_DEVICE_QUERY' or soc['logical_device'] not in range(len(cards)):
        raise ValueError('DEPLOYMENT_LIVE_LOGICAL_DEVICE_REQUIRED')
    boards={};hashes={}
    for card in cards:
        result=subprocess.run(['/usr/local/bin/npu-smi','info','-t','board','-i',str(card)],
                              capture_output=True,timeout=20,check=True)
        fields={s.split(':',1)[0].strip():s.split(':',1)[1].strip() for s in result.stdout.decode().splitlines() if ':' in s}
        boards[str(card)]={k:fields[k] for k in ('Software Version','Firmware Version','Product Name')}
        hashes[str(card)]=hashlib.sha256(result.stdout+result.stderr).hexdigest()
    board=next(iter(boards.values()))
    if any(b!=board for b in boards.values()):raise ValueError('DEPLOYMENT_BOARD_IDENTITY_SPLIT')
    return dict(source='LIVE_TRUSTED_HOST_PROBE',rank=worker.rank,hardware_logical_device=soc['logical_device'],
                driver=board['Software Version'],firmware=board['Firmware Version'],observed_boards=boards,raw_sha256=hashes)


def policy_initializer(path, sha256):
    # Parse before installing the hook; re-read the exact same bytes on each
    # Worker after model load. No authority is created merely by importing.
    read_policy(path,sha256)
    def initialize(worker):
        policy=read_policy(path,sha256)
        from .deployment_extension import initialize_deployment
        grants=policy['operators']
        return initialize_deployment(worker,source=policy['source'],
            authorize_operator=lambda operator,action: action in grants.get(operator,()),
            operator=policy['product_operator'],persistent_operator=policy['persistent_operator'],
            registry=policy['registry'],observe_host=lambda w:live_host(w,policy['physical_cards']))
    return initialize


def install_load_hook(worker_class, initializer):
    original=worker_class.load_model
    if getattr(original,'_dcat_deployment_startup',False):return
    @wraps(original)
    def load_model(worker,*args,**kwargs):
        result=original(worker,*args,**kwargs)
        if not callable(getattr(worker,'demoncat_deployment_control',None)):
            raise ValueError('DEPLOYMENT_STABLE_WORKER_EXTENSION_REQUIRED')
        initializer(worker)
        return result
    load_model._dcat_deployment_startup=True
    worker_class.load_model=load_model


def register():
    """vLLM general plugin; inert unless the deployment explicitly opts in."""
    callback=_initializer
    if callback is None:
        path=os.environ.get('DCAT_DEPLOYMENT_POLICY')
        sha=os.environ.get('DCAT_DEPLOYMENT_POLICY_SHA256')
        if not path and not sha:return
        if not path or not sha:raise ValueError('DEPLOYMENT_POLICY_AND_SHA_REQUIRED')
        callback=policy_initializer(path,sha)
    from vllm_ascend.worker.worker import NPUWorker
    install_load_hook(NPUWorker,callback)
    from .qwen38.kv_engine import register as register_kv
    register_kv()
