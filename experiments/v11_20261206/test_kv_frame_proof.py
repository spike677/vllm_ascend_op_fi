import copy
import unittest
from dcatpfi_tools.b3_role_trial import position_results
from fault_injection.b3.storage import SlotLedger
from fault_injection.b3.kv_proof_budget import proof_limit_for_targets

class Tests(unittest.TestCase):
    def fixture(self):
        proof=dict(site='x',generation='g',bytes=4,consumer_reads=1,boundary='ACTUAL_ENGINE_BEFORE_FREE',before_sha256='a'*64,restored_sha256='a'*64)
        status=dict(targets=[dict(name='x',applied=2,consumed=2,failed=0,effect=[dict(changed_elements=1)])],requests=['a','b'],kv_restore_proofs=[dict(proof,request_id=r) for r in ('a','a','b')],kv_proof_records_total=3,kv_proof_records_dropped=0)
        record=dict(rank=3,targets=status['targets'],frames=2,frame_records=[dict(sequence=1,scheduled={'a':4},target_count_delta=[[1,1,0]]),dict(sequence=2,scheduled={'a':1,'b':3},target_count_delta=[[1,1,0]])])
        return status,record
    def test_exact_request_writes_not_total_calls(self):
        status,record=self.fixture()
        def review(s,r):return position_results([dict(rank=3,ok=True,value=s)],(3,),kind='kv',recovery_proven=True,frame_records=[r])[0]
        self.assertEqual(review(status,record)['binding_progress'],'validated')
        for mode in ('missing','duplicate','schedule','count','dropped','sequence','no_frames'):
            s,r=copy.deepcopy((status,record))
            if mode=='missing':s['kv_restore_proofs'].pop();s['kv_proof_records_total']-=1
            if mode=='duplicate':s['kv_restore_proofs'][-1]['request_id']='a'
            if mode=='schedule':r['frame_records'][1]['scheduled']={'a':1}
            if mode=='count':r['frame_records'][1]['target_count_delta']=[[0,1,0]]
            if mode=='dropped':s['kv_proof_records_dropped']=1
            if mode=='sequence':r['frame_records'][1]['sequence']=1
            if mode=='no_frames':r['frame_records']=[]
            with self.subTest(mode=mode):self.assertEqual(review(s,r)['reason'],'READ_NOT_CONFIRMED')
    def test_daily_b8_cohort_fits_bounded_proof_capacity(self):
        import torch
        self.assertEqual(proof_limit_for_targets(16),1024)
        self.assertEqual(proof_limit_for_targets(1),256)
        self.assertEqual(proof_limit_for_targets(1000),8192)
        for invalid in (0,-1,True):
            with self.assertRaises(ValueError):proof_limit_for_targets(invalid)
        ledger=SlotLedger(16,proof_limit_for_targets(16));cache=torch.zeros((1,1,1,2),dtype=torch.bfloat16)
        for i in range(512):
            notice=dict(request_id=str(i),request_generation='a'*32,allocation_block_size=1,pages=[[0,0]],group_id=0)
            ledger.capture('x',cache,[0],notice,torch.tensor(True));ledger.consumed('x',str(i));ledger.release(notice)
        self.assertEqual(len(ledger.proofs),512);self.assertEqual(ledger.proof_records_dropped,0)
        self.assertEqual(ledger.bytes,0)
