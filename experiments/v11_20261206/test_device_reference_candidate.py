import unittest
import torch
from device_reference_candidate import key_reference,activation_reference
from fault_injection.b3.acceptance_trace import AcceptanceTrace

class DeviceReferenceProposalTests(unittest.TestCase):
    def test_reference_has_no_replacement_input_and_detects_wrong_bytes(self):
        x=torch.tensor([[.25,-.25,10,-10]],dtype=torch.bfloat16);scale=torch.ones(1)
        q,s=activation_reference(x,scale,'saturation')
        self.assertEqual(q.tolist(),[[64,-64,127,-128]])
        self.assertEqual(s.tolist(),[1/256]);self.assertEqual(x.tolist(),[[.25,-.25,10,-10]])
        trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
        event=trace.begin(site='q',frame=1,request_ids=['r'],eligible=True)
        bad=q.clone();bad[0,0]+=1
        with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):trace.prepare(event,q,bad,q)
        self.assertEqual(trace.events[event]['counts']['applied'],0)

    def test_key_granularity_pre_scale_and_invalid_layout(self):
        x=torch.tensor([[[7.,-7.],[1.,-1.]]],dtype=torch.bfloat16)
        token=key_reference(x,granularity='token',format='integer')
        head=key_reference(x,granularity='head',format='integer')
        self.assertEqual(token.tolist(),[[[7/16,-7/16],[7/16,-7/16]]])
        self.assertEqual(head.tolist(),[[[7/16,-7/16],[1/16,-1/16]]])
        pre=key_reference(x,granularity='token',format='integer',pre_rope=x*2)
        self.assertEqual(pre.tolist(),[[[7/8,-7/8],[7/8,-7/8]]])
        with self.assertRaisesRegex(ValueError,'LAYOUT'):
            key_reference(x,granularity='token',format='integer',pre_rope=x[:,:,:1])

if __name__=='__main__':unittest.main()
