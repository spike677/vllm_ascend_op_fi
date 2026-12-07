import unittest
import torch
from fault_injection.b3.native_tail_fragment import region
from fault_injection.b3.native_region_probe import digest


class NativeTailFragmentTests(unittest.TestCase):
    def test_actual_new_decode_v_and_per_head_tail_reference(self):
        cache=torch.ones(2,128,2,256,dtype=torch.bfloat16);before=cache.clone()
        value,proof=region(cache,129,dict(token_count=1,token_start=1,slots=[129]))
        expected=value.clone().view(2,256);expected[:,224:]=0
        self.assertEqual(proof['expected_sha256'],digest(expected))
        self.assertEqual(proof['indices'],list(range(224,256))+list(range(480,512)))
        self.assertTrue(torch.equal(cache,before))

    def test_prefill_wrong_slot_wrong_layout_refuse(self):
        cache=torch.ones(2,128,2,256,dtype=torch.bfloat16)
        for value,slot,m in ((cache,129,dict(token_count=1,token_start=0,slots=[129])),
                (cache,129,dict(token_count=1,token_start=1,slots=[128])),
                (cache.float(),129,dict(token_count=1,token_start=1,slots=[129]))):
            with self.assertRaises(ValueError):region(value,slot,m)


if __name__=='__main__':unittest.main()
