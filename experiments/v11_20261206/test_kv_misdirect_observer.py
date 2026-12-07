import inspect
import unittest
from types import SimpleNamespace as NS
import torch
from fault_injection.b3.kv_misdirect import call
from fault_injection.b3.storage import SlotLedger
import test_kv_backend_observer as backend_fixture


class KVMisdirectObserverTests(unittest.TestCase):
    def test_device_snapshot_is_transferred_before_host_hashing(self):
        from fault_injection.b3.kv_misdirect_observer import digest
        from fault_injection.b3.sampling_contract_observer import digest as host_digest
        calls=[];value=torch.tensor([1.,2.],dtype=torch.bfloat16)
        class DeviceOnly:
            def detach(self):calls.append('detach');return self
            def cpu(self):calls.append('cpu');return value.clone()
            def contiguous(self):raise AssertionError('device bytes passed to numpy')
        self.assertEqual(digest(DeviceOnly()),host_digest(value))
        self.assertEqual(calls,['detach','cpu'])

    def test_baseline_reads_actual_postwrite_without_mutation(self):
        backend,o,args=backend_fixture.KVBackendObserverTests().fixture();r=o.calls.runtime
        o.configure(r,[('layer.3',backend,'writer',backend.writer)],o.schemas,misdirect_baseline=True)
        expected_k=backend.key_cache.clone();expected_v=backend.value_cache.clone()
        expected_k.view(-1,2,8).index_copy_(0,args[4].slot_mapping,args[1])
        expected_v.view(-1,2,8).index_copy_(0,args[4].slot_mapping,args[2])
        with o.scope('execute_model',(NS(num_scheduled_tokens={'actual':3}),),{}):backend.writer(*args)
        self.assertEqual(o.errors,[])
        self.assertTrue(torch.equal(backend.key_cache,expected_k));self.assertTrue(torch.equal(backend.value_cache,expected_v))
        rows=[e for e in o.events if e['kind']=='kv_backend_end'][0]['misdirect_baseline']
        self.assertEqual(rows['in_block']['destination_proof']['destination'],16)
        self.assertEqual(rows['cross_block']['destination_proof']['destination'],36)
        self.assertFalse(rows['in_block']['mutation_performed'])

    def run_case(self,relation,*,corrupt_saved=False):
        backend,o,args=backend_fixture.KVBackendObserverTests().fixture();r=o.calls.runtime
        r.owner='test-owner';r.recipe={'handler':'misdirect','block_relation':relation};r.indices={'layer.3':0}
        r.counts=torch.zeros((1,3),dtype=torch.int64);r.call_ordinals=[0];r.sequence=1
        r.kv_ledger=SlotLedger(1000000);r.acceptance_trace=None;r.failure=None
        o.configure(r,[('layer.3',backend,'writer',backend.writer),('layer.3',backend,'reader',backend.reader)],o.schemas)
        if corrupt_saved:
            original=r.kv_ledger.capture
            def wrong(*a,**kw):
                original(*a,**kw)
                entry=r.kv_ledger.entries[(a[0],a[3]['request_id'])]
                entry['writes'][-1][1][0].zero_()
            r.kv_ledger.capture=wrong
        binding=inspect.signature(backend.writer).bind(*args)
        before_k=backend.key_cache.clone();before_v=backend.value_cache.clone()
        with o.scope('execute_model',(NS(num_scheduled_tokens={'actual':3}),),{}):
            result=call(r,'layer.3',backend,r.kv_notices['actual'],[39,16,17],torch.tensor(True),binding,backend.writer)
        self.assertIs(result[1],args[1]);self.assertIsNone(__import__('sys').getprofile())
        return backend,o,r,args,before_k,before_v

    def test_real_writer_postwrite_snapshots_and_no_extra_invocation(self):
        for relation in ('in_block','cross_block'):
            backend,o,r,args,before_k,before_v=self.run_case(relation)
            self.assertEqual(o.errors,[])
            rows=[e for e in o.events if e['kind']=='kv_misdirect_result'];self.assertEqual(len(rows),1)
            proof=rows[0]['bytes_proof'];self.assertIsNotNone(proof)
            self.assertFalse(proof['reader_proven']);self.assertFalse(proof['recovery_proven'])
            self.assertEqual(len([e for e in o.events if e['kind']=='kv_backend_end' and e['boundary']=='writer']),1)
            r.kv_ledger.consumed('layer.3','actual');r.kv_ledger.consumed('layer.3/value','actual')
            r.kv_ledger.release(r.kv_notices['actual'])
            before_k.view(-1,2,8).index_copy_(0,args[4].slot_mapping,args[1])
            before_v.view(-1,2,8).index_copy_(0,args[4].slot_mapping,args[2])
            self.assertTrue(torch.equal(backend.key_cache,before_k));self.assertTrue(torch.equal(backend.value_cache,before_v))

    def test_old_source_in_lease_cannot_claim_postwrite_restore(self):
        backend,o,r,args,_,_=self.run_case('in_block',corrupt_saved=True)
        self.assertTrue(any('RESTORE_MUST_USE_POSTWRITE' in e for e in o.errors),o.errors)
        self.assertFalse(any(e['kind']=='kv_misdirect_result' for e in o.events))
        self.assertFalse(o.misdirect.pending)
