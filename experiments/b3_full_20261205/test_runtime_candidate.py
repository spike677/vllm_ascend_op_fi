import types
import unittest
from unittest import mock
import torch

from fault_injection.b3.runtime import Runtime
from fault_injection.b3.group import Group
from fault_injection.b3.recipes import RECIPES
from fault_injection.b3 import primitives


@torch.library.custom_op('b3_fulltest::npu_fused_infer_attention_score',mutates_args=())
def real_cache_read(key:torch.Tensor,value:torch.Tensor)->torch.Tensor:
    return key+value


class Norm(torch.nn.Module):
    def forward(self, x): return x + 0


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm=Norm();self.post_attention_layernorm=Norm()
        self.mlp=Norm();self.linear_attn=Norm()
    def forward(self,x):
        return self.mlp(self.linear_attn(self.post_attention_layernorm(self.input_layernorm(x))))


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=torch.nn.ModuleList([Layer(),Layer()])
        self.weight=torch.nn.Parameter(torch.ones(8,dtype=torch.bfloat16),requires_grad=False)
        self.final=Norm()
    def forward(self,x):
        for layer in self.layers:x=layer(x)
        return self.final(x)*self.weight
    def compute_logits(self,x):return x


class Runner:
    def __init__(self):self.model=Model();self.input_batch=types.SimpleNamespace(req_ids=[])
    def execute_model(self,scheduler):
        self.input_batch.req_ids=list(scheduler.num_scheduled_tokens)
        return self.model.compute_logits(self.model(torch.ones((len(scheduler.num_scheduled_tokens),8),dtype=torch.bfloat16)))


class RuntimeCandidateTests(unittest.TestCase):
    def test_tp_startup_is_initialized_without_communication_capability(self):
        from fault_injection.b3 import tp_execution_policy
        with mock.patch.object(tp_execution_policy,'initialize') as initialize:
            r=self.make()
        initialize.assert_called_once_with(r)
        self.assertFalse(any(r.catalogue[n]['recipe']['kind']=='communication' for n in r.target_cache))

    def test_native_hccl_state_is_explicit_in_audit_and_blocks_clean_claim(self):
        r=self.make(members=(0,1));r.enable('b3.row18.norm_output','one',1)
        state=dict(state=1,buffer_bytes=32,library_sha256='a'*64)
        r.hccl_native=types.SimpleNamespace(audit=lambda:dict(state))
        audit=r.audit();self.assertTrue(audit['recovery_required']);self.assertEqual(audit['hccl_buffer_bytes'],32)
        with self.assertRaisesRegex(ValueError,'HCCL_STATE_NOT_RELEASED'):r.clean('one',1)
        self.assertEqual(r.owner,'one')
        state.update(state=0,buffer_bytes=0)
        self.assertTrue(r.clean('one',1)['restored']);self.assertFalse(r.audit()['recovery_required'])

    def test_changed_preinstalled_dispatcher_invalidates_cached_identity(self):
        r=self.make();original=r.model.compute_logits
        r.model.compute_logits=lambda x:x
        with self.assertRaisesRegex(ValueError,'DISPATCH_BINDING_CHANGED'):r.bootstrap()
        with self.assertRaisesRegex(ValueError,'DISPATCH_BINDING_CHANGED'):
            r.enable('b3.row18.norm_output','one',1)
        self.assertIsNone(r.owner)
        r.model.compute_logits=original
        r.enable('b3.row18.norm_output','one',1);r.clean('one',1)

    def make(self,members=(8,10,12,14),local=0,mode='daily'):
        worker=types.SimpleNamespace(rank=members[local],model_runner=Runner())
        def exchange(row):return [dict(row,rank=member) for member in members]
        return Runtime(worker,exchange=exchange,group=Group(members,local),mode=mode)

    def test_acceptance_transient_records_real_consumer_without_changing_fault_math(self):
        scheduler=types.SimpleNamespace(num_scheduled_tokens={'a':1,'b':1})
        outputs=[]
        for mode in ('daily','acceptance'):
            r=self.make(members=(0,1),mode=mode);before=r.runner.execute_model(scheduler)
            r.enable('b3.row18.norm_output','one',1);outputs.append(r.runner.execute_model(scheduler))
            if mode=='acceptance':
                summary=r.status()['acceptance_trace'];self.assertTrue(summary['complete'])
                self.assertGreater(summary['counts']['applied'],0)
                self.assertEqual(summary['counts']['applied'],summary['counts']['restored'])
                self.assertEqual(r.acceptance_trace.page(0,1)['events'][0]['request_ids'],['a','b'])
                self.assertNotIn('events',summary)
            else:self.assertIsNone(r.status()['acceptance_trace'])
            r.clean('one',1);self.assertTrue(torch.equal(r.runner.execute_model(scheduler),before))
        self.assertTrue(torch.equal(outputs[0],outputs[1]))

    def test_four_rank_norm_daily_batch_and_recovery(self):
        for local in range(4):
            runtime=self.make(local=local)
            scheduler=types.SimpleNamespace(num_scheduled_tokens={'a':1,'b':1})
            baseline=runtime.runner.execute_model(scheduler)
            runtime.enable('b3.row18.norm_output','one',1)
            changed=runtime.runner.execute_model(scheduler)
            self.assertTrue(torch.equal(changed,baseline*(256**4)))
            self.assertIsNone(runtime.failure)
            self.assertTrue(all(t['consumed']>0 for t in runtime.status()['targets']))
            runtime.clean('one',1)
            self.assertTrue(torch.equal(runtime.runner.execute_model(scheduler),baseline))
            self.assertEqual(runtime.audit()['active_hooks'],0)

    def test_frame_observation_requires_measurement_and_keeps_scheduler_ids(self):
        r=self.make(members=(0,1));scheduler=types.SimpleNamespace(num_scheduled_tokens={'second':8,'first':4})
        r.enable('b3.row18.norm_output','one',1);r.runner.execute_model(scheduler)
        self.assertEqual(r.frame_evidence.rows,[])
        r.measurement=True;r.runner.execute_model(scheduler)
        page=r.frame_evidence.page();self.assertTrue(page['complete'])
        self.assertEqual(page['frames'][0]['scheduled'],scheduler.num_scheduled_tokens)
        self.assertEqual(page['frames'][0]['owner'],'one')
        self.assertTrue(all(row==[1,1,0] for row in page['frames'][0]['target_count_delta']))
        r.clean('one',1)

    def test_acceptance_refusal_returns_original_without_counting_a_write(self):
        r=self.make(members=(0,1),mode='acceptance')
        scheduler=types.SimpleNamespace(num_scheduled_tokens={'a':1})
        baseline=r.runner.execute_model(scheduler)
        r.enable('b3.row18.norm_output','one',1)
        with mock.patch.object(r.acceptance_trace,'prepare',side_effect=ValueError('TEST_REFERENCE_MISMATCH')):
            output=r.runner.execute_model(scheduler)
        self.assertTrue(torch.equal(output,baseline))
        self.assertEqual(r.failure,'TEST_REFERENCE_MISMATCH')
        self.assertFalse(r.acceptance_trace.summary()['complete'])
        self.assertTrue(all(t['applied']==t['consumed']==0 for t in r.status()['targets']))
        self.assertGreater(sum(t['failed'] for t in r.status()['targets']),0)
        self.assertFalse(r.pending);self.assertFalse(r.trace_pending)
        r.clean('one',1);self.assertFalse(r.audit()['recovery_required'])

    def test_acceptance_cannot_start_a_type_without_its_evidence_path(self):
        r=self.make(members=(0,1),mode='acceptance')
        cap=r.inspect('b3.row26.attention_destination')
        self.assertFalse(cap['supported'])
        self.assertIn('ACCEPTANCE_EVIDENCE_IMPLEMENTATION_PENDING',cap['reason'])
        with self.assertRaisesRegex(ValueError,'ACCEPTANCE_EVIDENCE_IMPLEMENTATION_PENDING'):
            r.enable('b3.row26.attention_destination','one',1)
        self.assertIsNone(r.owner);self.assertEqual(r.snapshots,[])

    def test_single_rank_generation_mismatch_stops_before_model_step(self):
        r=self.make(members=(0,1),mode="acceptance");called=[]
        r.model.register_forward_pre_hook(lambda *args:called.append(True))
        r.enable('b3.row18.norm_output','one',1)
        r.exchange=lambda row:[row,dict(row,rank=1,generation=row['generation']+1)]
        with self.assertRaisesRegex(ValueError,'GENERATION_MODE_DIVERGED'):
            r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'a':1}))
        self.assertTrue(r.quarantined);self.assertEqual(called,[])
        self.assertTrue(all(t['applied']==0 for t in r.status()['targets']))

    def test_logits_join_uses_actual_batch_order_and_strict_request_prefix(self):
        r=self.make(members=(2,5));r.measurement=True;r.request_ids=['cmpl-a','cmpl-b']
        r.runner.input_batch.req_ids=['cmpl-b','cmpl-a']
        values=torch.ones(2,8);values[0,0]=float('nan')
        r.model.compute_logits(values)
        self.assertEqual(r.evidence('cmpl-b')['requests']['cmpl-b'][0]['nan'],1)
        self.assertEqual(r.evidence('cmpl-a')['requests']['cmpl-a'][0]['nan'],0)
        self.assertEqual(r.evidence('cmpl')['requests'].keys(),{'cmpl-a','cmpl-b'})
        self.assertEqual(r.evidence('cmpl-aa')['requests'],{})

    def test_catalogue_is_67_explicit_names_and_no_pending_enable(self):
        r=self.make()
        self.assertEqual(len(RECIPES),67)
        self.assertEqual(len(r.bootstrap()['recipes']),67)
        self.assertFalse(r.inspect('generic.kv.zero')['supported'])
        with self.assertRaises(ValueError):r.enable('generic.kv.zero','one',1)
        self.assertIsNone(r.owner)
        with self.assertRaisesRegex(ValueError,'UNKNOWN_RECIPE'):r.enable('generic.activation.made_up','one',1)

    def test_generic_zero_all_semantic_targets_both_requests(self):
        r=self.make(members=(2,5))
        scheduler=types.SimpleNamespace(num_scheduled_tokens={'a':1,'b':1})
        baseline=r.runner.execute_model(scheduler)
        r.enable('generic.activation.zero','one',1)
        fault=r.runner.execute_model(scheduler)
        self.assertTrue(torch.equal(fault,torch.zeros_like(fault)))
        self.assertEqual(len(r.targets),8)
        self.assertIsNone(r.failure)
        r.clean('one',1)
        self.assertTrue(torch.equal(r.runner.execute_model(scheduler),baseline))

    def test_transient_cycles_do_not_retain_old_kv_proofs(self):
        r=self.make();r.kv_ledger=types.SimpleNamespace(entries={},proofs=[{'old_owner':True}])
        r.enable('b3.row18.norm_output','new',1)
        self.assertEqual(r.status()['kv_restore_proofs'],[])
        r.clean('new',1)

    def test_fp8_lattice_matches_real_cpu_encoding_then_one_mantissa_bit(self):
        x=torch.linspace(-500,500,1000).reshape(10,10,10)
        maximum=x.abs().amax(dim=(-2,-1),keepdim=True);scale=maximum/448/16
        encoded=(x/scale).clamp(-448,448).to(torch.float8_e4m3fn)
        expected=torch.bitwise_and(encoded.view(torch.uint8),252).view(torch.float8_e4m3fn).float()*scale
        result,valid=primitives.key_quant(x,granularity='token',format='floating')
        self.assertTrue(bool(valid))
        self.assertTrue(torch.equal(result,expected))

    def test_generic_kv_changes_both_new_regions_and_restores_before_free(self):
        for mode in ('daily','acceptance'):
            with self.subTest(mode=mode):self._kv_cycle(mode)

    def _kv_cycle(self,mode):
        class AscendAttentionBackendImpl:
            def __init__(self):
                self.key_cache=torch.arange(16).to(torch.bfloat16).reshape(4,2,1,2)
                self.value_cache=self.key_cache.clone()+32
            def do_kv_cache_update(self,layer,key,value,kv_cache,slot_mapping):
                self.key_cache.view(-1,1,2).index_copy_(0,slot_mapping,key)
                self.value_cache.view(-1,1,2).index_copy_(0,slot_mapping,value)
            def reshape_and_cache(self,query,key,value,kv_cache,attn_metadata,output):
                self.do_native_write(key,value,attn_metadata.slot_mapping)
                return query,key,value,output
            def do_native_write(self,key,value,slots):
                self.key_cache.view(-1,1,2).index_copy_(0,slots,key)
                self.value_cache.view(-1,1,2).index_copy_(0,slots,value)
            def forward_impl(self):return real_cache_read(self.key_cache,self.value_cache)
        runner=Runner();attention=torch.nn.Module();attention.o_proj=torch.nn.Linear(2,2)
        attention.attn=torch.nn.Identity();attention.attn.impl=AscendAttentionBackendImpl()
        runner.model.layers[0].self_attn=attention
        worker=types.SimpleNamespace(rank=0,model_runner=runner)
        runtime=Runtime(worker,exchange=lambda row:[dict(row,rank=i) for i in (0,1)],group=Group((0,1),0),mode=mode)
        runtime.barrier_seen=True
        runtime.enable('generic.kv.zero','one',1)
        site='layers.0.self_attn.attn';impl=attention.attn.impl
        notice=dict(sequence=1,request_id='r',request_generation='g',allocation_block_size=2,group_id=0,
                    pages=[[0,1]],token_start=0,token_count=2,full_attention_layers=[site])
        runtime.page_notice('before_execute',notice);runtime.request_ids=['r']
        before_k,before_v=impl.key_cache.clone(),impl.value_cache.clone()
        key=torch.ones((2,1,2),dtype=torch.bfloat16);value=key*2
        result=impl.reshape_and_cache(key,key,value,[impl.key_cache,impl.value_cache],
                types.SimpleNamespace(slot_mapping=torch.tensor([2,3]),num_actual_tokens=2),key)
        self.assertIs(result[1],key);self.assertIs(result[2],value)
        self.assertTrue(torch.equal(impl.key_cache[1],torch.zeros_like(impl.key_cache[1])))
        self.assertTrue(torch.equal(impl.value_cache[1],torch.zeros_like(impl.value_cache[1])))
        if mode=='acceptance':
            trace=runtime.acceptance_trace
            self.assertEqual(trace.summary()['counts']['applied'],2)
            self.assertEqual(trace.summary()['counts']['consumed'],0)
            self.assertFalse(trace.summary()['complete'])
        impl.forward_impl()
        runtime.page_notice('before_free',dict(notice,sequence=2))
        self.assertTrue(torch.equal(impl.key_cache,before_k));self.assertTrue(torch.equal(impl.value_cache,before_v))
        self.assertEqual(len(runtime.kv_ledger.proofs),2)
        if mode=='acceptance':
            self.assertTrue(trace.summary()['complete'])
            self.assertEqual(trace.summary()['counts']['restored'],2)
            self.assertTrue(all(e['slot_ids']==[2,3] and e['request_ids']==['r'] for e in trace.events))
            self.assertFalse(runtime.kv_trace_events)
        runtime.clean('one',1)

    def test_generic_logits_observed_by_real_sampling_and_padding_unchanged(self):
        class SamplingRunner(Runner):
            def execute_model(self,scheduler):
                self.logits=super().execute_model(scheduler)
                return self.logits
            def sample_tokens(self):return self.logits.argmax(dim=-1)
        runner=SamplingRunner();runner.model.config=types.SimpleNamespace(vocab_size=7)
        runner.model.lm_head=torch.nn.Linear(8,8)
        worker=types.SimpleNamespace(rank=0,model_runner=runner)
        runtime=Runtime(worker,exchange=lambda row:[dict(row,rank=i) for i in (0,1)],group=Group((0,1),0),mode='acceptance')
        runtime.enable('generic.logits.nan','one',1)
        out=runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'r':1}))
        self.assertEqual(int(torch.isnan(out).sum()),1)
        self.assertTrue(torch.isfinite(out[:,-1]).all())
        self.assertFalse(runtime.acceptance_trace.summary()['complete'])
        runner.sample_tokens()
        self.assertEqual(runtime.status()['targets'][0]['consumed'],1)
        self.assertIsNone(runtime.failure)
        self.assertTrue(runtime.acceptance_trace.summary()['complete'])
        self.assertEqual(runtime.acceptance_trace.page()['events'][0]['readers'],['aten::argmax'])
        runtime.clean('one',1)


if __name__=='__main__':unittest.main()
