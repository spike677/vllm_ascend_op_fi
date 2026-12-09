"""Read metadata around the original KV allocation/release methods, unchanged calls."""
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import threading
import time

_lock = threading.RLock()
_sequence = 0


def snapshot(obj, args, kwargs):
    values = vars(obj)
    request = args[0] if args else kwargs.get('request')
    req = vars(request) if hasattr(request, '__dict__') else {}
    return dict(request_id=req.get('request_id'), last_sched_seq=req.get('last_sched_seq'),
        processed_step_seq=values.get('processed_step_seq'), sched_step_seq=values.get('sched_step_seq'),
        defer_block_free=values.get('defer_block_free'),
        deferred_frees=len(values['deferred_frees']) if 'deferred_frees' in values else None,
        kwargs={k: v for k, v in kwargs.items() if type(v) in (str, int, bool, type(None))})


def emit(value):
    global _sequence
    with _lock:
        _sequence += 1
        if _sequence > 200000:
            raise RuntimeError('ENGINE_OBSERVATION_BUDGET_EXCEEDED')
        value.update(sequence=_sequence, pid=os.getpid(), time_ns=time.time_ns())
        root = Path('/evidence/engine-events'); root.mkdir(exist_ok=True)
        with (root/(str(os.getpid())+'.jsonl')).open('a') as f:
            f.write(json.dumps(value)+'\n')


def install():
    if os.environ.get('DCAT_V2_READONLY_AUTHORITY') != 'determinism-and-survey-only':
        return
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.block_pool import BlockPool
    for cls, names in ((Scheduler, ('_free_request', '_free_request_blocks', '_drain_deferred_frees')),
                       (KVCacheManager, ('allocate_slots', 'free', 'pop_blocks_for_free')),
                       (KVCacheCoordinator, ('free', 'pop_blocks_for_free')),
                       (BlockPool, ('get_new_blocks', 'free_blocks'))):
        for name in names:
            original = getattr(cls, name)
            if getattr(original, '_v2_readonly', False):
                continue
            def build(original, label):
                @functools.wraps(original)
                def observed(obj, *args, **kwargs):
                    emit(dict(phase='before', method=label, state=snapshot(obj, args, kwargs)))
                    try:
                        result = original(obj, *args, **kwargs)
                    except BaseException as error:
                        emit(dict(phase='raised', method=label, error=type(error).__name__))
                        raise
                    emit(dict(phase='after', method=label, state=snapshot(obj, args, kwargs),
                              returned_blocks=len(result) if type(result) in (list, tuple) else None))
                    return result
                observed._v2_readonly = True
                return observed
            path = Path(inspect.getsourcefile(original))
            emit(dict(phase='installed', method=cls.__name__+'.'+name, source=str(path),
                      source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            setattr(cls, name, build(original, cls.__name__+'.'+name))
