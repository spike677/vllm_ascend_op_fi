"""Host task completion is independent of the Python collective return."""
import threading
import time
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.communication import NativeHCCL

class Library:
    def __init__(self):
        self.state=0;self.error=0;self.disarms=0;self.buffer=0;self.disarm_error=0
    def b3_hccl_arm(self,ptr,count):self.state=1;return 0
    def b3_hccl_state(self):return self.state
    def b3_hccl_error(self):return self.error
    def b3_hccl_buffer_bytes(self):return self.buffer
    def b3_hccl_disarm(self):
        self.disarms+=1
        if self.disarm_error:return self.disarm_error
        self.state=0;self.buffer=0;return 0

def native():
    n=NativeHCCL.__new__(NativeHCCL);n.lib=Library();return n

class CompletionTests(unittest.TestCase):
    def test_async_host_collective_return_waits_without_replay(self):
        n=native();x=torch.ones(4);calls=[];threads=[]
        def original(value):
            calls.append(value);n.lib.state=2;n.lib.buffer=8
            def finish():time.sleep(.025);n.lib.state=3
            t=threading.Thread(target=finish);threads.append(t);t.start();return value
        self.assertIs(n.run(x,original),x)
        for t in threads:t.join()
        self.assertEqual(len(calls),1);self.assertEqual(n.lib.disarms,1)
        self.assertIsNone(n._pending_operand);self.assertEqual(n.lib.buffer,0)
    def test_armed_and_inflight_timeout_never_disarm_or_free(self):
        for state in (1,2):
            n=native();x=torch.ones(4);calls=[]
            def original(value):calls.append(value);n.lib.state=state;return value
            with patch.object(n,'await_completion',side_effect=lambda:native_wait(n,.003)):
                with self.assertRaisesRegex(RuntimeError,'COMPLETION_TIMEOUT'):n.run(x,original)
            self.assertEqual(len(calls),1);self.assertEqual(n.lib.disarms,0)
            self.assertIs(n._pending_operand,x)
    def test_original_exception_is_preserved_and_inflight_retained(self):
        n=native();x=torch.ones(4)
        error=RuntimeError('FIRST_ORIGINAL_FAILURE')
        def original(value):n.lib.state=2;raise error
        with self.assertRaises(RuntimeError) as caught:n.run(x,original)
        self.assertIs(caught.exception,error);self.assertEqual(n.lib.disarms,0)
        self.assertIs(n._pending_operand,x)
    def test_completed_native_error_releases_but_is_not_success(self):
        n=native()
        def original(value):n.lib.state=3;n.lib.error=17;return value
        with self.assertRaisesRegex(RuntimeError,'REAL_CALL_UNPROVEN'):n.run(torch.ones(4),original)
        self.assertEqual(n.lib.disarms,1);self.assertIsNone(n._pending_operand)
    def test_cleanup_error_does_not_mask_first_error(self):
        n=native();error=RuntimeError('FIRST_ORIGINAL_FAILURE')
        def original(value):n.lib.state=3;n.lib.disarm_error=2;raise error
        with self.assertRaises(RuntimeError) as caught:n.run(torch.ones(4),original)
        self.assertIs(caught.exception,error);self.assertIsNotNone(n._pending_operand)
    def test_unexpected_state_cannot_be_reported_completed(self):
        n=native()
        with self.assertRaisesRegex(RuntimeError,'UNEXPECTED_STATE'):n.await_completion(.003)
    def test_evidence_return_callback_waits_before_reading_log(self):
        import ctypes,json,os,tempfile,types
        from pathlib import Path
        from fault_injection.b3.native_hccl_evidence import Evidence,LIBRARY_SHA
        with tempfile.TemporaryDirectory() as folder:
            evidence=Evidence.__new__(Evidence);evidence.path=Path(folder)/'hccl.jsonl'
            before=torch.ones((2,2),dtype=torch.bfloat16);calls=[]
            def wait():
                calls.append('completed')
                evidence.path.write_text(''.join(json.dumps(dict(pid=os.getpid(),order=1,
                    symbol='HcclAllReduce',phase=p,send='0x1234',count=4,state=2,result=0))+'\n'
                    for p in ('quantized_before_real_hccl','entry','real_completed')))
            def copy(target,size):ctypes.memmove(target.value,before.data_ptr(),size);return size
            evidence.native=types.SimpleNamespace(await_completion=wait,sha=LIBRARY_SHA,
                lib=types.SimpleNamespace(b3_hccl_state=lambda:3,b3_hccl_error=lambda:0,
                    b3_hccl_copy_quantized=copy,b3_hccl_changed=lambda:0,b3_hccl_scale=lambda:1.0))
            proof=evidence.collect(0,before,fault=True)
            self.assertEqual(calls,['completed'])
            self.assertEqual(proof['quantized_sha256'],proof['reference_sha256'])
    def test_evidence_timeout_keeps_original_completion_failure(self):
        import types
        from pathlib import Path
        from fault_injection.b3.native_hccl_evidence import Evidence
        e=Evidence.__new__(Evidence);e.path=Path('definitely-not-a-native-log.jsonl')
        def wait():raise RuntimeError('B3_NATIVE_HCCL_COMPLETION_TIMEOUT')
        e.native=types.SimpleNamespace(await_completion=wait)
        with self.assertRaisesRegex(RuntimeError,'COMPLETION_TIMEOUT'):
            e.collect(0,torch.ones(4),fault=True)
    def test_rank_local_completion_delays_both_finish_without_replay(self):
        results=[];errors=[];threads=[]
        def rank(delay):
            n=native();x=torch.ones(4);calls=[];done=[]
            def original(value):
                calls.append(value);n.lib.state=2
                t=threading.Timer(delay,lambda:setattr(n.lib,'state',3));done.append(t);t.start();return value
            try:n.run(x,original);results.append((len(calls),n.lib.state,n.lib.disarms))
            except BaseException as e:errors.append(e)
            finally:
                for t in done:t.join()
        for delay in (.003,.025):
            t=threading.Thread(target=rank,args=(delay,));threads.append(t);t.start()
        for t in threads:t.join(timeout=2);self.assertFalse(t.is_alive())
        self.assertEqual(errors,[]);self.assertEqual(results,[(1,0,1),(1,0,1)])

def native_wait(n,timeout):return NativeHCCL.await_completion(n,timeout)
if __name__=='__main__':unittest.main()
