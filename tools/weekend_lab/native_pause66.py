"""Offline test of pause semantics from the reviewed framework source snapshots.

Inputs are the vendor vllm/v1/engine/core.py files. Only the specified methods
from known digests run, using a CPU scheduler and executor double. No services.
"""
from __future__ import annotations

import ast
from concurrent.futures import Future
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Literal, get_args

PIN={'q':'7d1fd5b0f520a087e26459a06f9161e5ad710f71e9e39b5c1d8380d72c32a973',
     'v':'458fd729771681b124d3a4d5b1c575f689bf789a5e0c8cc9f5c524eb6ec84f87'}


def check(cond,reason):
    if not cond:
        raise ValueError(reason)


def methods(raw,family):
    check(sha256(raw).hexdigest()==PIN[family],'UNREVIEWED_SOURCE')
    module=ast.parse(raw)
    core={'is_scheduler_paused','resume_scheduler','_finish_pause','reset_prefix_cache'}
    process={'has_work','pause_scheduler','_pause_complete'}
    if family=='q':
        process.update(('pause_generation','resume_scheduler'))
        core.add('_set_kv_cache_reclaimable')
    subset=[]
    lines={}
    for name,wanted in (('EngineCore',core),('EngineCoreProc',process)):
        cls,=[c for c in module.body if isinstance(c,ast.ClassDef) and c.name==name]
        cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
        check(len(cls.body)==len(wanted) and {f.name for f in cls.body}==wanted,'SOURCE_METHODS')
        lines[name]={n.name:[n.lineno,n.end_lineno] for n in cls.body}
        subset.append(cls)
    env=dict(get_args=get_args,PauseMode=Literal['abort','keep','wait'],partial=partial,
             Future=Future,Any=Any,PauseState=SimpleNamespace(UNPAUSED=0,PAUSED_ALL=1,PAUSED_NEW=2),
             CheckpointState=SimpleNamespace(PREPARING=1,RESTORING=2))
    exec(compile(ast.Module(body=subset,type_ignores=[]),'vllm/v1/engine/core.py','exec'),env)
    return env['EngineCoreProc'],lines


class Scheduler:
    pause_state=0
    def set_pause_state(self,state):
        self.pause_state=state
    def has_requests(self):
        return False
    def reset_prefix_cache(self,reset_running_requests,reset_connector):
        return not reset_running_requests and not reset_connector


def audit(raw,family):
    cls,lines=methods(raw,family)
    core=cls()
    core._checkpoint_state=SimpleNamespace(is_restored=True)
    core.scheduler=Scheduler()
    core.engines_running=False
    core._kv_cache_reclaimable=False
    core._idle_state_callbacks=[]
    core.batch_queue=[object()]
    calls=[]
    core.model_executor=SimpleNamespace(collective_rpc=calls.append)
    fn='pause_generation' if family=='q' else 'pause_scheduler'
    pause=getattr(core,fn)
    # Queued execution must delay completion.
    future=pause(mode='wait',clear_cache=False)
    check(isinstance(future,Future) and not future.done() and not calls,'EARLY_COMPLETION')
    core.batch_queue.clear()
    core._idle_state_callbacks.pop()(core)
    check(future.result(timeout=0) is None and calls==['synchronize_device'],'DRAIN')
    core.resume_scheduler()
    # A inspects. B pauses between A's inspection and A's pause. No owner is returned.
    initial=core.is_scheduler_paused()
    other=pause(mode='wait',clear_cache=False)
    occupied=core.is_scheduler_paused()
    own=pause(mode='wait',clear_cache=False)
    cache=core.reset_prefix_cache(False,False)
    core.resume_scheduler()
    check(not initial and occupied and other is None and own is None and
          not core.is_scheduler_paused() and cache is True,'EXPECTED_COUNTEREXAMPLE')
    return dict(source=sha256(raw).hexdigest(),lines=lines,api=fn,queued_waited=True,
                device_sync_requested=True,first_controller_saw_paused=initial,
                second_controller_paused=occupied,second_result=other,first_result=own,
                paused_after_first_resumes=core.is_scheduler_paused(),
                prefix_reset_return=cache,owner_verified=False,proof_of_empty_cache=False,
                cpu_only=True,devices_used=False,qualification_granted=False)


if __name__=='__main__':
    src,output=map(Path,sys.argv[1:])
    evidence={}
    for k in ('q2','q3','v2','v3'):
        evidence[k]=audit((src/k/'v1/engine/core.py').read_bytes(),k[0])
    output.write_bytes((json.dumps(evidence,sort_keys=True,indent=2)+'\n').encode())
    print(list(evidence))
