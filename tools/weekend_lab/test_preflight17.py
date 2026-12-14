import unittest
from q4_preflight import weight_block,checked_refusal

class Preflight(unittest.TestCase):
    def test_dtype(self):
        for name in ('b3.row2.weight_bit_corruption','generic.weight.zero'):
            self.assertTrue(weight_block(name,[dict(weight_dtype='torch.bfloat16')]))
            self.assertTrue(weight_block(name,[{}]))
            self.assertIsNone(weight_block(name,[dict(weight_dtype='torch.int8')]))
    def test_safe(self):
        audit=dict(owner=None,recovery_required=False,active_hooks=0,kv_leases=0,method_pins=0,
            snapshots=0,native_regions=0,hccl_state=0,hccl_buffer_bytes=0,pending=0)
        rows=[dict(rank=r,ok=False,audit=dict(rank=r,**audit)) for r in range(2)]
        reply=dict(exit_code=4,state_unchanged=True,scheduler_paused=False,service_healthy=True,ranks=rows)
        self.assertTrue(checked_refusal(reply,4))
        for overrides in [dict(service_healthy=False),dict(state_unchanged=False),dict(scheduler_paused=True),dict(ranks=rows[:1])]:
            self.assertFalse(checked_refusal({**reply,**overrides},4))
        rows[-1]['audit']['snapshots']=1
        self.assertFalse(checked_refusal(reply,4))
