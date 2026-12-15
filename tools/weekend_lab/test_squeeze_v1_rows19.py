from types import SimpleNamespace as Obj
import unittest
import numpy as np
from fault_injection.b3.quant_squeeze_v1_rows import v1_schedule,v1_projection_spans


class V1Rows(unittest.TestCase):
    def setUp(self):
        self.scheduler=Obj(scheduled_spec_decode_tokens={},num_scheduled_tokens={'a':1,'b':3},
                           total_num_scheduled_tokens=4)
        self.counts=np.array([3,1],dtype=np.int32)
        self.prepared=(None,None,4)
        self.r=Obj(input_batch=Obj(req_ids=['b','a'],req_id_to_index={'b':0,'a':1},num_reqs=2),
            vllm_config=Obj(parallel_config=Obj(prefill_context_parallel_size=1),speculative_config=None),
            use_dcp=False,dcp_size=1,query_start_loc=Obj(np=np.array([0,3,4,99])),
            num_scheduled_tokens=Obj(np=np.array([3,1,77])),req_indices=Obj(np=np.array([0,0,0,1,55])))

    def frame(self):return v1_schedule(self.r,self.scheduler,self.counts,self.prepared)

    def test_order_and_reused_storage(self):
        frame=self.frame()
        self.r.req_indices.np[:]=1
        self.r.query_start_loc.np[:]=0
        self.scheduler.num_scheduled_tokens.clear()
        spans=v1_projection_spans(frame,4)
        self.assertEqual([(r.sequence,r.start,r.stop) for r in spans],[('b',0,3),('a',3,4)])
        for n in (2,8):
            with self.assertRaisesRegex(ValueError,'LOCAL_MAP'):v1_projection_spans(frame,n)

    def test_slot_and_count(self):
        self.r.input_batch.req_id_to_index={'b':1,'a':0}
        with self.assertRaisesRegex(ValueError,'SCHEDULE'):self.frame()
        self.r.input_batch.req_id_to_index={'b':0,'a':1}
        self.counts[:]=[1,3]
        with self.assertRaisesRegex(ValueError,'COUNTS'):self.frame()

    def test_all_vectors(self):
        for name in ['req_indices','query_start_loc','num_scheduled_tokens']:
            a=getattr(self.r,name).np
            old=a[1]
            a[1]=33
            with self.assertRaises(ValueError):self.frame()
            a[1]=old
        self.r.req_indices.np=np.zeros(2)
        with self.assertRaisesRegex(ValueError,'CPU_VECTOR'):self.frame()

    def test_remapped_streams(self):
        self.r.use_dcp=True
        with self.assertRaisesRegex(ValueError,'REDISTRIBUTION'):self.frame()
        self.r.use_dcp=False
        self.scheduler.scheduled_spec_decode_tokens={'a':[4]}
        with self.assertRaisesRegex(ValueError,'DRAFT'):self.frame()
        self.scheduler.scheduled_spec_decode_tokens={}
        self.prepared=(None,object(),4)
        with self.assertRaisesRegex(ValueError,'DRAFT'):self.frame()
