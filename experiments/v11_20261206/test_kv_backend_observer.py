import sys
from types import SimpleNamespace as NS
import unittest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from fault_injection.b3.kv_backend_observer import KVBackendObserver
from test_kv_slot_contract import notice

COPY='aten::index_copy_(Tensor(a!) self, int dim, Tensor index, Tensor source) -> Tensor(a!)'


class Backend:
    def __init__(self):
        self.key_cache=torch.zeros((12,4,2,8),dtype=torch.bfloat16)
        self.value_cache=torch.zeros_like(self.key_cache);self.bad=False;self.raises=False

    def writer(self,query,key,value,kv_cache,attn_metadata,output):
        if self.raises:raise RuntimeError('actual writer failed')
        slots=attn_metadata.slot_mapping
        self.key_cache.view(-1,2,8).index_copy_(0,slots,key+1 if self.bad else key)
        self.value_cache.view(-1,2,8).index_copy_(0,slots,value)
        return query,key,value,output

    def reader(self,query,key,value,kv_cache,attn_metadata,output):
        return self.key_cache.view(-1,2,8).index_select(0,attn_metadata.slot_mapping).sum(dim=-1)


class KVBackendObserverTests(unittest.TestCase):
    def fixture(self):
        backend=Backend();runner=NS(input_batch=NS(_req_ids=['actual'],req_id_to_index={'actual':0}))
        runtime=NS(request_ids=['actual'],kv_notices={'actual':notice()})
        o=KVBackendObserver(torch.nn.Module(),runner,rank=0)
        o.configure(runtime,[('layer.3',backend,'writer',backend.writer),('layer.3',backend,'reader',backend.reader)],{COPY})
        metadata=NS(num_actual_tokens=3,slot_mapping=torch.tensor([39,16,17]),block_tables=torch.tensor([[9,4]]),seq_lens=torch.tensor([6]))
        key=torch.arange(48,dtype=torch.bfloat16).reshape(3,2,8)
        args=(key,key,key+2,(backend.key_cache,backend.value_cache),metadata,torch.zeros_like(key))
        return backend,o,args

    def test_nested_opaque_writer_and_reader_are_observed_without_replay(self):
        backend,o,args=self.fixture();lib=torch.library.Library('dcat_kv_probe','FRAGMENT');calls=[]
        try:
            lib.define('outer(Tensor x) -> Tensor')
            def actual(x):
                calls.append('once');backend.writer(*args);return backend.reader(*args)
            lib.impl('outer',actual,'CPU')
            with o.scope('execute_model',(NS(num_scheduled_tokens={'actual':3}),),{}):
                result=torch.ops.dcat_kv_probe.outer(args[0])
        finally:lib._destroy()
        self.assertEqual(calls,['once']);self.assertTrue(torch.equal(result,args[1].sum(dim=-1)))
        self.assertEqual(o.errors,[]);self.assertIsNone(sys.getprofile())
        writes=[e for e in o.events if e.get('schema')==COPY]
        self.assertEqual(len(writes),2)
        self.assertTrue(all(e['kv_boundary'] and e['actual_options_complete'] and e['actual_options']['dim']==0 for e in writes))
        boundaries=[e for e in o.events if e['kind']=='kv_backend_end']
        self.assertEqual([e['boundary'] for e in boundaries],['writer','reader'])
        self.assertEqual(len(boundaries[0]['written_sha256']),2)
        starts=[e for e in o.events if e['kind']=='kv_backend_begin']
        for row in starts:
            self.assertEqual(row['slot_values'],[39,16,17])
            self.assertEqual(row['block_table_values'],[[9,4]])
            self.assertEqual(row['slot_tensor'][0]['shape'],[3])
            self.assertEqual(row['block_table_tensor'][0]['shape'],[1,2])
        first=starts[0]
        # The callback's sliced view is already dead at the actual writer.
        # Its live metadata owner must keep the same allocation identity.
        self.assertEqual(first['slot_source_tensor'][0]['storage_id'],first['slot_tensor'][0]['storage_id'])
        self.assertEqual(first['slot_tensor'][0]['storage_id'],writes[0]['inputs']['index'][0]['storage_id'])

    def test_existing_product_dispatch_mode_keeps_real_calls(self):
        backend,o,args=self.fixture();calls=[]
        class ProductMode(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                if str(func._schema)==COPY:calls.append(str(func._schema))
                return func(*args,**(kwargs or {}))
        with ProductMode(),o.scope('execute_model',(NS(num_scheduled_tokens={'actual':3}),),{}):
            backend.writer(*args)
        self.assertEqual(calls,[COPY,COPY]);self.assertEqual(o.errors,[])
        self.assertEqual(len([e for e in o.events if e.get('schema')==COPY]),2)

    def test_wrong_written_bytes_fail_capture_without_rewriting_data(self):
        backend,o,args=self.fixture();backend.bad=True
        with o.scope('execute_model',(NS(num_scheduled_tokens={'actual':3}),),{}):backend.writer(*args)
        self.assertTrue(any('WRITER_BYTES_DIFFER' in e for e in o.errors));self.assertIsNone(sys.getprofile())
        actual=backend.key_cache.view(-1,2,8).index_select(0,args[4].slot_mapping)
        self.assertTrue(torch.equal(actual,args[1]+1))

    def test_real_writer_exception_propagates_and_modes_are_removed(self):
        backend,o,args=self.fixture();backend.raises=True
        with self.assertRaisesRegex(RuntimeError,'actual writer failed'):
            with o.scope('execute_model',(NS(num_scheduled_tokens={'actual':3}),),{}):backend.writer(*args)
        self.assertIsNone(sys.getprofile());self.assertFalse(o.calls.pending)
        self.assertTrue(o.errors);self.assertEqual(float(torch.ones(2).sum()),2)

    def test_foreign_profile_is_not_replaced(self):
        backend,o,args=self.fixture();callback=lambda *a:None;sys.setprofile(callback)
        try:
            with self.assertRaisesRegex(ValueError,'FOREIGN_PROFILER'):
                with o.scope('execute_model',(NS(num_scheduled_tokens={'actual':3}),),{}):backend.writer(*args)
            self.assertIs(sys.getprofile(),callback)
        finally:sys.setprofile(None)


if __name__=='__main__':unittest.main()
