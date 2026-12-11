import unittest
from dataclasses import dataclass,replace
import torch
from fault_injection.b3.shared_prepared import SharedPreparedLedger

@dataclass(frozen=True)
class Packet:
    quantized:torch.Tensor
    scale:torch.Tensor
    output_dtype:torch.dtype

class SharedTests(unittest.TestCase):
    def setUp(self):
        self.source=torch.arange(12,dtype=torch.bfloat16).reshape(3,4)
        self.packet=Packet(self.source.to(torch.int8),torch.ones(3),torch.bfloat16)
        self.context=dict(owner='a',generation=1,frame=2,request_ids=['r'])
        self.ledger=SharedPreparedLedger()
        self.calls=0
    def produce(self):
        def transform(source,q,s):
            self.calls+=1
            return q,s*64
        return self.ledger.produce(self.packet,self.source,declared_type=Packet,producer='main',
            consumers={'main':'full','indexer':'prefix'},transform=transform,**self.context)
    def begin(self,packet,consumer,**kw):
        return self.ledger.begin(packet,declared_type=Packet,consumer=consumer,**dict(self.context,**kw))
    def test_one_producer_two_real_consumers(self):
        p=self.produce();key,src,q,s=self.begin(p,'main')
        self.assertEqual(self.calls,1);self.assertTrue(torch.equal(s,torch.full((3,),64.)))
        self.assertFalse(self.ledger.complete(key,'main',numeric_calls=1)['complete'])
        prefix=replace(p,quantized=p.quantized[:2],scale=p.scale[:2])
        key,src,q,s=self.begin(prefix,'indexer');self.assertEqual(tuple(src.shape),(2,4))
        done=self.ledger.complete(key,'indexer',numeric_calls=1)
        self.assertEqual(done['consumers'],{'main':1,'indexer':1});self.assertTrue(done['complete'])
        self.ledger.assert_empty();self.assertEqual(self.ledger.bytes,0)
        self.assertTrue(torch.equal(self.packet.scale,torch.ones(3)))
    def test_private_packet_and_nonprefix_refused(self):
        p=self.produce()
        self.assertNotEqual(p.quantized.data_ptr(),self.packet.quantized.data_ptr())
        with self.assertRaisesRegex(ValueError,'PRODUCER_JOIN'):
            self.begin(replace(p,quantized=p.quantized[1:],scale=p.scale[1:]),'indexer')
        with self.assertRaisesRegex(ValueError,'FULL_ROWS'):
            self.begin(replace(p,quantized=p.quantized[:1],scale=p.scale[:1]),'main')
    def test_context_and_duplicate_consumer(self):
        p=self.produce()
        for kw in ({'owner':'b'},{'generation':2},{'frame':3},{'request_ids':['other']}):
            with self.assertRaisesRegex(ValueError,'CONTEXT_CHANGED'):self.begin(p,'main',**kw)
        key,*_=self.begin(p,'main')
        with self.assertRaisesRegex(ValueError,'DUPLICATE_CONSUMER'):self.begin(p,'main')
        self.ledger.complete(key,'main',numeric_calls=1)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_CONSUMER'):self.begin(p,'main')
    def test_missing_numeric_reader_not_success(self):
        p=self.produce();key,*_=self.begin(p,'main')
        with self.assertRaisesRegex(ValueError,'ONE_REAL_QMM'):self.ledger.complete(key,'main',numeric_calls=0)
        with self.assertRaisesRegex(ValueError,'INFLIGHT'):self.ledger.clear_after_recovery()
        self.ledger.abort(key,'main')
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):self.ledger.assert_empty()
        self.ledger.clear_after_recovery();self.ledger.assert_empty()
    def test_mutation_detected_for_source_and_packet(self):
        for name in ('original','source','private'):
            self.setUp();p=self.produce()
            target={'original':self.packet.quantized,'source':self.source,'private':p.scale}[name]
            target.add_(1)
            with self.assertRaisesRegex(ValueError,'BYTES_CHANGED'):self.begin(p,'main')
    def test_budgets_and_inference_mode(self):
        self.ledger=SharedPreparedLedger(byte_limit=1)
        with self.assertRaisesRegex(ValueError,'BYTE_BUDGET'):self.produce()
        self.assertEqual(self.calls,0);self.ledger.assert_empty()
        with torch.inference_mode():
            self.setUp();p=self.produce()
            for consumer in ('main','indexer'):
                key,*_=self.begin(p,consumer);self.ledger.complete(key,consumer,numeric_calls=1)
            self.ledger.assert_empty()

if __name__=='__main__':unittest.main()
