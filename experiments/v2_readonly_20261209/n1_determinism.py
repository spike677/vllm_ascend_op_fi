"""Observe the upstream deterministic setter and installed replacements.

No invocation of the setter from this module; no argument or return changes.
Only dedicated readonly N1 workers with the explicit trace switch install it.
"""
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

CALLS=[]
ERRORS=[]


def observe_setter(npu, emit):
    original=npu.set_deterministic_level
    if getattr(original,'_n1_determinism_observer',False):
        raise ValueError('N1_DETERMINISM_OBSERVER_ALREADY_INSTALLED')
    def record(value):
        CALLS.append(value)
        try:emit(value)
        except Exception as error:ERRORS.append(type(error).__name__)
    @functools.wraps(original)
    def call(*args,**kwargs):
        level=args[0] if len(args)==1 and not kwargs else kwargs.get('level') if not args else None
        receipt=dict(level=level if type(level) is int else None,pid=os.getpid(),returned=False)
        try:
            result=original(*args,**kwargs)
        except BaseException as error:
            receipt['error']=type(error).__name__
            record(receipt)
            raise
        receipt['returned']=True
        record(receipt)
        return result
    call._n1_determinism_observer=True
    npu.set_deterministic_level=call
    return original,call


def install():
    if os.environ.get('DCAT_N1_DETERMINISM_TRACE')!='1':return
    if os.environ.get('DCAT_V2_READONLY_AUTHORITY')!='determinism-and-survey-only':
        raise ValueError('N1_DETERMINISM_READONLY_AUTHORITY_REQUIRED')
    import torch_npu
    root=Path('/evidence/determinism');root.mkdir(exist_ok=True)
    def emit(record):
        with (root/(str(os.getpid())+'.jsonl')).open('a') as f:f.write(json.dumps(record)+'\n')
    observe_setter(torch_npu.npu,emit)


def facts():
    import torch,torch_npu
    b=sys.modules.get('vllm_ascend.batch_invariant')
    if b is None:return dict(status='MODULE_NOT_LOADED',effective=False)
    from vllm_ascend.ascend_config import get_ascend_config
    path=Path(inspect.getsourcefile(b))
    result=dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        env_requested=os.environ.get('VLLM_BATCH_INVARIANT')=='1',
        registry_live=b._batch_invariant_LIB is not None,
        norm_replaced=torch_npu.npu_add_rms_norm is b.add_rms_norm,
        sum_replaced=torch.sum is b.reduce_sum,
        weight_nz_mode=get_ascend_config().weight_nz_mode,
        hccl=os.environ.get('HCCL_DETERMINISTIC'),lccl=os.environ.get('LCCL_DETERMINISTIC'),
        has_triton=b.HAS_TRITON,has_ascendc=b.HAS_ASCENDC_BATCH_INVARIANT,
        setter_calls=list(CALLS),capture_errors=list(ERRORS))
    result['effective']=(result['env_requested'] and result['registry_live'] and result['norm_replaced']
        and result['weight_nz_mode']==0 and result['hccl']=='strict' and result['lccl']=='1'
        and any(r['level']==3 and r['returned'] for r in CALLS)
        and (not result['has_ascendc'] or result['sum_replaced']) and not ERRORS)
    result['scope']='initialization and live replacements; output determinism requires repeated requests'
    return result
