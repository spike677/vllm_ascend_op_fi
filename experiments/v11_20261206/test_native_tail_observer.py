import types
import unittest
from unittest.mock import patch
import torch
from test_native_lease_observer import native,Event
from test_native import paged
from fault_injection.b3.native import KVTail
from fault_injection.b3.kv_backend_observer import KVBackendObserver
from fault_injection.b3.native_tail_observer import TailCalls
from fault_injection.b3.native_tail_fragment import review_lease

class Backend:
    def __init__(self,r):
        self.r=r;self.key_cache=torch.zeros(12,4,2,64,dtype=torch.bfloat16);self.value_cache=torch.zeros_like(self.key_cache)
    def writer(self,query,key,value,kv_cache,attn_metadata,output):
        self.key_cache.view(-1,2,64).index_copy_(0,attn_metadata.slot_mapping,key)
        self.value_cache.view(-1,2,64).index_copy_(0,attn_metadata.slot_mapping,value)
        return query,key,value,output
    def reader(self,query,key,value,kv_cache,attn_metadata,output):
        if self.r.owner is None or getattr(self,'outer_mode',False):return paged(self.value_cache,attn_metadata.block_tables)[0]
        with KVTail(self.r,'layer.3',self):return paged(self.value_cache,attn_metadata.block_tables)[0]

class NativeTailObserverTests(unittest.TestCase):
    def exercise(self,fault,outer_mode=False):
        notice=dict(request_id='p',request_generation='gen',full_attention_layers=['layer.3'],group_id=0,
            pages=[[0,9]],allocation_block_size=4,token_start=3,token_count=1)
        r=types.SimpleNamespace(native=native() if fault else None,native_config={},owner='owner' if fault else None,
            generation=1,in_step=True,sequence=1,request_ids=['p'],boot_id='boot',indices={'layer.3':0},
            counts=torch.zeros(1,3,dtype=torch.int64),failure=None,recipe={'kind':'native_kv'},
            kv_notices={'p':notice},native_kv_writes={})
        b=Backend(r);runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p'],req_id_to_index={'p':0}))
        o=KVBackendObserver(torch.nn.Module(),runner,rank=0)
        o.configure(r,[('layer.3',b,'writer',b.writer),('layer.3',b,'reader',b.reader)],())
        o.native_tail=TailCalls(o,r,baseline=not fault)
        if fault and outer_mode:
            b.outer_mode=True;original=b.reader
            def outer(*args):
                with KVTail(r,'layer.3',b):return original(*args)
            b.reader=outer
        meta=types.SimpleNamespace(num_actual_tokens=1,slot_mapping=torch.tensor([39]),block_tables=torch.tensor([[9]]),seq_lens=torch.tensor([4]))
        value=torch.ones(1,2,64,dtype=torch.bfloat16);args=(value,value,value,(b.key_cache,b.value_cache),meta,torch.zeros_like(value))
        with patch.object(torch,'npu',types.SimpleNamespace(Event=Event),create=True),patch('fault_injection.b3.native_tail_observer.factory',side_effect=lambda *a:native()):
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':1}),),{}):
                b.writer(*args)
                if fault:r.native_kv_writes={'layer.3':dict(slot=39,valid=torch.tensor(True))}
                result=b.reader(*args)
        o.remove();self.assertEqual(o.errors,[]);self.assertTrue(torch.equal(b.value_cache.view(-1,2,64)[39],value[0]))
        return o,result
    def test_original_tail_fault_real_consumer_and_new_v_restore(self):
        baseline,a=self.exercise(False);fault,b=self.exercise(True)
        self.assertFalse(torch.equal(a,b))
        self.assertEqual(next(e for e in baseline.events if e['kind']=='native41_private')['private_probe']['native_regions'],0)
        e=next(e for e in fault.events if e['kind']=='native41_fault')
        proof=review_lease([fault.events[i] for i in e['lease_sequences']],e['reference'],e['target'][0],e['reader_sequence'])
        self.assertEqual(proof['changed_elements'],64)

    def test_resealed_wrong_tail_bytes_and_false_recovery_refuse(self):
        import copy
        from fault_injection.b3.environment import fingerprint
        fault,_=self.exercise(True)
        entry=next(e for e in fault.events if e['kind']=='native41_fault')
        original=[fault.events[i] for i in entry['lease_sequences']]
        for index,field in ((1,'sha256'),(3,'sha256')):
            events=copy.deepcopy(original);events[index]['after'][field]='f'*64
            events[index]['proof_sha256']=fingerprint({k:v for k,v in events[index].items() if k not in ('kind','sequence','proof_sha256')})
            with self.assertRaises(ValueError):review_lease(events,entry['reference'],entry['target'][0],entry['reader_sequence'])
        events=copy.deepcopy(original);events[2]['sequence']=entry['reader_sequence']-1
        with self.assertRaisesRegex(ValueError,'READ_ORDER'):review_lease(events,entry['reference'],entry['target'][0],entry['reader_sequence'])

    def test_reader_join_rejects_wrong_fresh_writer_and_missing_native_proof(self):
        import copy
        from fault_injection.b3.native_tail_join import review
        from fault_injection.b3.environment import fingerprint
        fault,_=self.exercise(True)
        e=next(e for e in fault.events if e['kind']=='native41_fault')
        begin=next(v for v in fault.events if v['kind']=='kv_backend_begin' and v['call']==e['reader_call'])
        proof=dict(io=dict(calls=[dict(site=e['site'],frame=e['frame'],mapping=begin['mapping'],
            writer=dict(written_sha256=['key',e['reference']['original_sha256']]),
            reader=dict(actual_cache_reader=True,call=e['reader_call'],operator_sequence=next(v['sequence'] for v in fault.events if v['kind']=='operator' and 'npu_fused_infer_attention_score' in v['schema'])))]),heads={})
        inner=fault.events[e['reader_sequence']];outer=fault.events[proof['io']['calls'][0]['reader']['operator_sequence']]
        for name in ('query','key','value','block_table'):outer['inputs'].setdefault(name,inner['inputs'][name])
        report=dict(phase='fault',roles={'attention.full_attention_backend':[e['site']]},
            pages=[fault.page(i,256) for i in range(0,len(fault.events),256)])
        with patch('fault_injection.b3.native_tail_join.backend_review',return_value=proof):
            self.assertEqual(len(review(report,{})['native_proofs']),1)
        bad=copy.deepcopy(proof);bad['io']['calls'][0]['writer']['written_sha256'][1]='f'*64
        with patch('fault_injection.b3.native_tail_join.backend_review',return_value=bad):
            with self.assertRaisesRegex(ValueError,'FRESH_WRITER'):review(report,{})
        bad=copy.deepcopy(report)
        for page in bad['pages']:
            for event in page['events']:
                if event['kind']=='native41_fault':event['kind']='unrelated'
            page['sha256']=fingerprint({k:v for k,v in page.items() if k!='sha256'})
        with patch('fault_injection.b3.native_tail_join.backend_review',return_value=proof):
            with self.assertRaisesRegex(ValueError,'READER_PROOF'):review(bad,{})

    def test_runtime_outer_native_mode_records_reader_before_restoration(self):
        o,_=self.exercise(True,outer_mode=True)
        entry=next(e for e in o.events if e['kind']=='native41_fault')
        leases=[o.events[i] for i in entry['lease_sequences']]
        self.assertEqual(review_lease(leases,entry['reference'],entry['target'][0],entry['reader_sequence'])['leases'],1)
        outer=next(e for e in o.events if e['kind']=='operator' and 'npu_fused_infer_attention_score' in e['schema'])
        self.assertLess(leases[-1]['sequence'],outer['sequence'])

if __name__=='__main__':unittest.main()
