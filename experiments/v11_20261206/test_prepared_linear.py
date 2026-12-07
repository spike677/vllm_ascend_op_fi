import unittest
from dataclasses import dataclass
import torch
from fault_injection.b3.prepared_linear import PreparedInputLedger,pair

@dataclass(frozen=True)
class Prepared:
    quantized: torch.Tensor
    scale: torch.Tensor
    output_dtype: torch.dtype

class PreparedTests(unittest.TestCase):
    def setUp(self):
        self.source=torch.arange(12,dtype=torch.bfloat16).reshape(3,4)
        self.value=Prepared(self.source.to(torch.int8),torch.ones(3),torch.bfloat16)
        self.context=dict(declared_type=Prepared,site='layer.qkv',owner='owner1',generation=1,frame=2,request_ids=['request1'])

    def test_actual_producer_pair_is_consumed_once(self):
        ledger=PreparedInputLedger();ledger.record(self.value,self.source,**self.context)
        source,q,scale=ledger.consume(self.value,**self.context)
        self.assertTrue(torch.equal(source,self.source));self.assertNotEqual(source.data_ptr(),self.source.data_ptr())
        self.assertIs(q,self.value.quantized);self.assertIs(scale,self.value.scale)
        ledger.assert_empty()
        with self.assertRaisesRegex(ValueError,'PRODUCER_NOT_OBSERVED'):ledger.consume(self.value,**self.context)

    def test_context_cannot_be_reused(self):
        for key,value in [('site','other'),('owner','owner2'),('generation',2),('frame',3),('request_ids',['other'])]:
            ledger=PreparedInputLedger();ledger.record(self.value,self.source,**self.context)
            with self.assertRaisesRegex(ValueError,'CONTEXT_CHANGED'):ledger.consume(self.value,**dict(self.context,**{key:value}))
            self.assertEqual(len(ledger.records),1)

    def test_mutation_and_unobserved_pair_refused(self):
        for which in ('source','quantized','scale'):
            self.setUp();ledger=PreparedInputLedger();ledger.record(self.value,self.source,**self.context)
            (self.source if which=='source' else getattr(self.value,which)).add_(1)
            with self.assertRaisesRegex(ValueError,'STORAGE_CHANGED'):ledger.consume(self.value,**self.context)
        self.setUp();ledger=PreparedInputLedger()
        with self.assertRaisesRegex(ValueError,'PRODUCER_NOT_OBSERVED'):ledger.consume(self.value,**self.context)

    def test_squeeze_alias_and_invalid_shapes(self):
        q=self.value.quantized.unsqueeze(1);s=self.value.scale.unsqueeze(1)
        a,b,_=pair(Prepared(q,s,torch.bfloat16),Prepared)
        self.assertEqual(a.data_ptr(),q.data_ptr());self.assertEqual(b.data_ptr(),s.data_ptr())
        for value in [Prepared(q.squeeze(1),s,torch.bfloat16),Prepared(q,None,torch.bfloat16),
                      Prepared(q,s.double(),torch.bfloat16),Prepared(q,s,torch.float32)]:
            with self.assertRaises(ValueError):pair(value,Prepared)

    def test_bounded_storage_and_recovery(self):
        ledger=PreparedInputLedger(limit=1);ledger.record(self.value,self.source,**self.context)
        with self.assertRaisesRegex(ValueError,'CAPACITY_OR_DUPLICATE'):ledger.record(self.value,self.source,**self.context)
        with self.assertRaisesRegex(ValueError,'UNCONSUMED_INPUT'):ledger.assert_empty()
        ledger.clear_after_recovery();ledger.assert_empty()
        self.assertEqual(ledger.bytes,0)

    def test_inference_mode_and_byte_budget(self):
        with torch.inference_mode():
            self.setUp();ledger=PreparedInputLedger();ledger.record(self.value,self.source,**self.context)
            ledger.consume(self.value,**self.context);ledger.assert_empty()
            ledger=PreparedInputLedger(byte_limit=1)
            with self.assertRaisesRegex(ValueError,'BYTE_BUDGET'):ledger.record(self.value,self.source,**self.context)
            self.assertEqual(ledger.bytes,0);ledger.assert_empty()

if __name__=='__main__':unittest.main()
