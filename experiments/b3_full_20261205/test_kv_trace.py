import types,unittest
import torch
from fault_injection.b3 import kv_trace
from fault_injection.b3.acceptance_trace import AcceptanceTrace


class KVTraceTests(unittest.TestCase):
    def runtime(self):
        return types.SimpleNamespace(acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='b'*64),
            sequence=1,kv_trace_events={},failure=None)

    def test_real_writer_mismatch_is_failed_even_when_restore_succeeds(self):
        r=self.runtime();cache=torch.ones((1,2,1,2),dtype=torch.bfloat16)
        notice=dict(request_id='r',request_generation=1,pages=[[0,0]],allocation_block_size=2)
        desired=torch.zeros((1,1,2),dtype=torch.bfloat16)
        event=kv_trace.prepare(r,'site',cache,[0],notice,desired,desired,desired)
        # Actual writer failed to install the expected replacement.
        kv_trace.written(r,event,cache,[0]);kv_trace.consumed(r,'site','r','REAL_FIA')
        kv_trace.restored(r,'r')
        self.assertFalse(r.acceptance_trace.summary()['complete'])
        self.assertEqual(r.failure,'B3_KV_ACTUAL_WRITE_REFERENCE_MISMATCH')
        self.assertEqual(r.acceptance_trace.events[0]['counts']['applied'],1)

    def test_uncommitted_preparation_cannot_become_a_consumer(self):
        r=self.runtime();cache=torch.ones((1,2,1,2),dtype=torch.bfloat16)
        notice=dict(request_id='r',request_generation=1,pages=[[0,0]],allocation_block_size=2)
        desired=torch.zeros((1,1,2),dtype=torch.bfloat16)
        kv_trace.prepare(r,'site',cache,[0],notice,desired,desired,desired)
        kv_trace.consumed(r,'site','r','REAL_FIA');kv_trace.restored(r,'r')
        self.assertEqual(r.acceptance_trace.summary()['counts']['consumed'],0)
        self.assertFalse(r.acceptance_trace.summary()['complete'])
        self.assertTrue(torch.equal(cache,torch.ones_like(cache)))
