"""Private full-buffer INT2 at the actual TP entry or pinned Native HCCL ABI."""
import ctypes
from .stack import source_matches
import hashlib
import os
import time
from pathlib import Path
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .vision import quant2


def actual(runtime):
    if runtime.model_device.type=='cpu':raise ValueError('B3_REAL_TP_COLLECTIVE_CONTEXT_REQUIRED')
    import vllm.distributed.parallel_state as ps
    import vllm.distributed.device_communicators.base_device_communicator as bc
    for module,key in ((ps,'tp.parallel_state'),(bc,'tp.communicator')):
        if not source_matches(runtime,key,module.__file__):raise ValueError('B3_TP_ENTRY_SOURCE_CHANGED')
    group=ps.get_tp_group()
    if tuple(group.ranks)!=runtime.group.members or group.rank_in_group!=runtime.group.local_rank:
        raise ValueError('B3_TP_COLLECTIVE_GROUP_CHANGED')
    return group


class NativeHCCL:
    def __init__(self):
        path=Path(os.environ.get('DCAT_B3_HCCL_LIBRARY',''));sha=os.environ.get('DCAT_B3_HCCL_SHA256','')
        if not path.is_absolute() or not path.is_file() or len(sha)!=64 or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError('B3_HCCL_LIBRARY_SHA_REQUIRED')
        try:self.lib=ctypes.CDLL(str(path),mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
        except OSError as error:raise ValueError('B3_NATIVE_HCCL_PRELOAD_REQUIRED') from error
        self.sha=sha
        self.lib.b3_hccl_arm.argtypes=[ctypes.c_void_p,ctypes.c_uint64]
        self.lib.b3_hccl_buffer_bytes.restype=ctypes.c_uint64
        self.lib.b3_hccl_copy_quantized.argtypes=[ctypes.c_void_p,ctypes.c_uint64]
        self.lib.b3_hccl_copy_quantized.restype=ctypes.c_uint64
        self.lib.b3_hccl_changed.restype=ctypes.c_uint64
        self.lib.b3_hccl_scale.restype=ctypes.c_float
        if self.lib.b3_hccl_state()!=0:raise ValueError('B3_HCCL_ALREADY_ARMED')

    def audit(self):
        return dict(state=self.lib.b3_hccl_state(),buffer_bytes=self.lib.b3_hccl_buffer_bytes(),library_sha256=self.sha)

    def await_completion(self,timeout=30.0):
        # ProcessGroup may return after enqueueing its host task. Native state 3
        # proves both the real HCCL return and its stream completion; a Python
        # return or device-wide synchronize alone is not that proof.
        deadline=time.monotonic()+timeout
        while True:
            state=self.lib.b3_hccl_state()
            if state==3:return
            if state not in (1,2):raise RuntimeError('B3_NATIVE_HCCL_UNEXPECTED_STATE:'+str(state))
            if time.monotonic()>=deadline:raise RuntimeError('B3_NATIVE_HCCL_COMPLETION_TIMEOUT')
            time.sleep(0.001)

    def run(self,operand,original,*,capture=False):
        lib=self.lib
        if lib.b3_hccl_arm(ctypes.c_void_p(operand.data_ptr()),operand.numel())!=0:
            raise RuntimeError('B3_HCCL_ARM_REFUSED')
        self._pending_operand=operand
        primary=None
        try:
            result=original(operand)
            self.await_completion()
            if lib.b3_hccl_state()!=3 or lib.b3_hccl_error()!=0:
                raise RuntimeError('B3_NATIVE_HCCL_REAL_CALL_UNPROVEN')
            if capture:
                proof=torch.empty(operand.shape,dtype=torch.bfloat16,device='cpu')
                size=proof.numel()*proof.element_size()
                copied=lib.b3_hccl_copy_quantized(ctypes.c_void_p(proof.data_ptr()),size)
                return result,dict(quantized=proof if copied==size else None,
                    changed=lib.b3_hccl_changed(),scale=lib.b3_hccl_scale(),library_sha256=self.sha)
            return result
        except BaseException as error:
            primary=error
            raise
        finally:
            # Never disarm or release the private operand while an enqueued
            # host task may still access it. Timeout/unknown state remains C.
            if lib.b3_hccl_state()==3:
                if lib.b3_hccl_disarm()!=0 or lib.b3_hccl_buffer_bytes()!=0:
                    cleanup=RuntimeError('B3_HCCL_NATIVE_STATE_NOT_RELEASED')
                    if primary is None:raise cleanup
                    if hasattr(primary,'add_note'):primary.add_note(str(cleanup))
                else:
                    self._pending_operand=None


def reduce(runtime,value,original):
    r=runtime
    r.collective_sequence+=1
    is_tensor=isinstance(value,torch.Tensor)
    state=dict(rank=r.rank,members=r.group.members,owner=r.owner,sequence=r.collective_sequence,
               shape=list(value.shape) if is_tensor else None,
               dtype=str(value.dtype) if is_tensor else type(value).__name__,recipe=r.recipe_sha256,
               layout_ok=is_tensor and value.dtype==torch.bfloat16 and value.is_contiguous())
    rows=r.group.checked_replies(r.exchange(state),sequence=r.collective_sequence,owner=r.owner)
    if any(row['shape']!=state['shape'] or row['dtype']!=state['dtype'] or row['recipe']!=state['recipe'] for row in rows):
        raise ValueError('B3_COLLECTIVE_CALL_DIVERGED')
    # Every rank must enter the same metadata exchange before rejecting a
    # local layout. Otherwise a peer can remain inside the CPU group gather.
    if any(row.get('layout_ok') is not True for row in rows):
        raise ValueError('B3_COLLECTIVE_BUFFER_LAYOUT')
    with _disable_current_modes():
        operand=quant2(value,1) if r.recipe['route']=='entry' else value.clone()
        events=[];refused=False;native_event=None;trace=getattr(r,'acceptance_trace',None)
        if trace is not None:
            from .quant_trace import prepare
            try:
                expected=quant2(value.detach().cpu(),1)
                if r.recipe['route']=='entry':events=prepare(r,'@tp',[('send_buffer',value,operand,expected)])
                else:
                    native_event=trace.begin(site='@tp/send_buffer',frame=r.sequence,request_ids=r.request_ids,eligible=True)
                    trace.prepare(native_event,value,expected,expected)
                for event,_ in events:
                    r.acceptance_trace.events[event]['collective']=dict(members=list(r.group.members),sequence=r.collective_sequence)
            except ValueError as error:
                if native_event is not None:trace.fail(native_event,str(error))
                r.failure=r.failure or str(error);r.counts[0,2].add_(1);refused=True
                operand=value.clone()
    if not refused and r.recipe['route']=='entry':
        from .effect_changes import observe
        observe(r,'@tp',value,operand,'send_buffer')
    native_proof=None
    if refused or r.recipe['route']=='entry':result=original(operand)
    elif trace is None and getattr(r,'effect_changes',None) is None:result=r.hccl_native.run(operand,original)
    else:result,native_proof=r.hccl_native.run(operand,original,capture=True)
    if result.shape!=value.shape or result.dtype!=value.dtype:
        raise RuntimeError('B3_COLLECTIVE_OUTPUT_LAYOUT_CHANGED')
    with _disable_current_modes():
        if native_proof is not None and getattr(r,'effect_changes',None) is not None:
            actual=native_proof['quantized']
            if actual is None:raise RuntimeError('B3_NATIVE_HCCL_QUANTIZED_COPY_INCOMPLETE')
            from .effect_changes import observe
            observe(r,'@tp',value.detach().cpu(),actual,'send_buffer')
        if native_proof is not None and trace is not None:
            from .acceptance_trace import tensor_record
            trace.applied(native_event);row=trace.events[native_event]
            row['collective']=dict(members=list(r.group.members),sequence=r.collective_sequence,
                native_library_sha256=native_proof['library_sha256'],changed=native_proof['changed'],scale=native_proof['scale'])
            actual=native_proof['quantized'];record=tensor_record(actual) if actual is not None else None
            row['native_quantized_before_real_hccl']=record
            if record is None or any(record[k]!=row['reference'][k] for k in ('shape','dtype','logical_sha256')):
                trace.fail(native_event,'B3_NATIVE_HCCL_REFERENCE_MISMATCH')
                r.failure=r.failure or 'B3_NATIVE_HCCL_REFERENCE_MISMATCH';r.counts[0,2].add_(1)
            events=[(native_event,value)]
        if events:
            from .quant_trace import consumed
            consumed(r,events,'TP_GROUP_ALL_REDUCE' if r.recipe['route']=='entry' else 'NATIVE_HCCL_ALL_REDUCE_COMPLETED')
        if not refused:r.counts[0,0].add_(1);r.counts[0,1].add_(1)
    # All writes belong to the private operand. The caller's buffer was never
    # leased or overwritten, including for an in-place Native collective.
    return result


def install(runtime):
    if not any(runtime.catalogue[n]['recipe']['kind']=='communication' for n in runtime.target_cache):return
    from .tp_execution_policy import check_call
    group=runtime.comm_group;original=group.all_reduce
    def all_reduce(value):
        if check_call(runtime) is False:return original(value)
        if runtime.owner is None or getattr(runtime,'daily_suspended',False) or runtime.recipe['kind']!='communication' or not runtime.in_step:
            return original(value)
        return reduce(runtime,value,original)
    runtime._pin(group,'all_reduce',all_reduce,permanent=True)
