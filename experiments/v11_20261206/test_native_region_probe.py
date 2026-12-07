import unittest
import torch
from fault_injection.b3.native_region_probe import private_roundtrip


class Native:
    def __init__(self,break_copy=False,break_restore=False):
        self.active={};self.serial=0;self.break_copy=break_copy;self.break_restore=break_restore
        self.consumptions=0
    def count(self):return len(self.active)
    def acquire(self,tensor):
        self.serial+=1;self.active[self.serial]=[tensor,tensor.clone(),False,False];return self.serial
    def copy(self,dst,src):
        self.active[dst][2]=True
        if not self.break_copy:self.active[dst][0].copy_(self.active[src][0])
    def consumed(self,token):self.active[token][3]=True;self.consumptions+=1
    def restore(self,token):
        tensor,saved,changed,consumed=self.active[token]
        if changed and not consumed:raise ValueError('NO_REAL_READER')
        if not self.break_restore:tensor.copy_(saved)
        del self.active[token]


class ProbeTests(unittest.TestCase):
    def test_real_copy_read_restore_and_model_untouched(self):
        value=torch.arange(1024,dtype=torch.float32).to(torch.bfloat16).reshape(2,512)
        before=value.clone();native=Native();proof=private_roundtrip(value,native)
        self.assertTrue(torch.equal(value.view(torch.int16),before.view(torch.int16)))
        self.assertEqual(native.consumptions,1)
        self.assertEqual(proof['original_sha256'],proof['restored_sha256'])
        self.assertFalse(proof['binding_granted']);self.assertFalse(proof['model_consumer_tested'])
    def test_multichunk_uses_existing_abi(self):
        proof=private_roundtrip(torch.zeros(600000,dtype=torch.bfloat16),Native())
        self.assertEqual(proof['chunks'],2)
    def test_broken_copy_and_restore_rejected(self):
        for args,code in [({'break_copy':True},'COPY_BYTES'),({'break_restore':True},'RESTORE_BYTES')]:
            with self.subTest(args=args),self.assertRaisesRegex(ValueError,code):
                private_roundtrip(torch.zeros(8,dtype=torch.bfloat16),Native(**args))
    def test_existing_lease_and_wrong_layout_rejected(self):
        native=Native();native.acquire(torch.zeros(8,dtype=torch.bfloat16))
        with self.assertRaisesRegex(ValueError,'FRESH_ABI'):private_roundtrip(torch.zeros(8,dtype=torch.bfloat16),native)
        with self.assertRaisesRegex(ValueError,'CONTIGUOUS_BF16'):private_roundtrip(torch.zeros(8),Native())
        with self.assertRaisesRegex(ValueError,'CONTIGUOUS_BF16'):private_roundtrip(torch.zeros(3,4,dtype=torch.bfloat16).T,Native())


if __name__=='__main__':unittest.main()
