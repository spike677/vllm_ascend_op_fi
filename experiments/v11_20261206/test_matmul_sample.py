import unittest
from types import SimpleNamespace
import torch
from fault_injection.b3.frame_evidence import FrameEvidence
from fault_injection.b3.matmul_sample import invoke

def runtime():
    r=SimpleNamespace(owner='o',recipe={'kind':'matmul'},daily_suspended=False,measurement=True,
        mode='acceptance',rank=0,sequence=4,generation=1,recipe_sha256='a'*64,request_ids=['r'],
        counts=torch.zeros((1,3),dtype=torch.int64),pending={},pending_origins={},weight_pointers={},
        consumer_operations=[],targets=['head'],failure=None,frame_evidence=FrameEvidence())
    e=r.frame_evidence;record=e.begin(rank=0,sequence=4,owner='o',generation=1,recipe_sha256='a'*64,
        scheduled={'r':1},counts=r.counts,skipped=0);e.finish(record,r.counts,0,failure=None)
    def unconsumed():r.counts[0,2]+=len(r.pending)
    r._record_unconsumed=unconsumed;r._trace_unconsumed=lambda:None
    return r

class Tests(unittest.TestCase):
    def test_real_numeric_read_and_exact_frame_delta(self):
        r=runtime();calls=[]
        def body():
            calls.append(1);x=torch.tensor([2.]);r.pending[x.untyped_storage().data_ptr()]=(0,x);r.counts[0,0]+=1
            return x+1
        self.assertEqual(invoke(SimpleNamespace(runtime=r),body).item(),3)
        self.assertEqual(len(calls),1);self.assertFalse(r.pending)
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        self.assertEqual(r.frame_evidence.page()['frames'][0]['target_count_delta'],[[1,1,0]])
        self.assertEqual(r.frame_evidence.page()['frames'][0]['consumer_boundary'],'sample_tokens')
    def test_missing_reader_is_failure_not_hit(self):
        r=runtime()
        def body():
            x=torch.tensor([2.]);r.pending[x.untyped_storage().data_ptr()]=(0,x);r.counts[0,0]+=1;return x
        invoke(SimpleNamespace(runtime=r),body)
        self.assertEqual(r.counts.tolist(),[[1,0,1]]);self.assertEqual(r.failure,'B3_SAMPLER_CONSUMER_UNPROVEN')
        self.assertEqual(r.frame_evidence.page()['frames'][0]['target_count_delta'],[[1,0,1]])
    def test_stale_frame_refused_before_call(self):
        for key,value in [('owner','other'),('sequence',3),('generation',2),('rank',1),('recipe_sha256','b'*64)]:
            r=runtime();r.frame_evidence.rows[-1][key]=value
            with self.assertRaisesRegex(ValueError,'IDENTITY_CHANGED'):invoke(SimpleNamespace(runtime=r),lambda:self.fail('called'))
    def test_foreign_and_duplicate_frame_refused(self):
        for change in ({'scheduled':{'other':1}},{'consumer_boundary':'sample_tokens'}):
            r=runtime();r.frame_evidence.rows[-1].update(change)
            with self.assertRaisesRegex(ValueError,'ALREADY_USED_OR_FOREIGN'):invoke(SimpleNamespace(runtime=r),lambda:self.fail('called'))
    def test_exception_never_replayed_or_sealed_success(self):
        r=runtime();calls=[]
        def body():calls.append(1);raise RuntimeError('original')
        with self.assertRaisesRegex(RuntimeError,'original'):invoke(SimpleNamespace(runtime=r),body)
        self.assertEqual(calls,[1]);self.assertNotIn('consumer_boundary',r.frame_evidence.rows[-1])
    def test_other_recipes_unchanged(self):
        r=runtime();r.recipe={'kind':'weight'};value=object()
        self.assertIs(invoke(SimpleNamespace(runtime=r),lambda:value),value)
        self.assertNotIn('consumer_boundary',r.frame_evidence.rows[-1])
if __name__=='__main__':unittest.main()
