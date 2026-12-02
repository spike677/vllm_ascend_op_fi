import copy,unittest
from types import SimpleNamespace as N
from tools.effect_kv import KVHitReader,row_evidence
from tools.product_effect_probe import COUNTERS


class KVEffects(unittest.TestCase):
    def test_long_questions_require_real_tokenizer_threshold_and_keep_eight_questions(self):
        from tools.effect_long_questions import query_prefill,rope8k
        from tools.product_effect_probe import canonical
        import hashlib
        q=query_prefill();self.assertEqual(len(q['questions']),8)
        self.assertEqual(q['sha256'],hashlib.sha256(canonical(q['questions'])).hexdigest())
        class Tokenizer:
            def encode(self,text,**kw):return [1]*5000 if text.startswith('Read these numbers:') else [2]*20
        q=rope8k(Tokenizer());self.assertEqual({len(x['prompt']) for x in q['questions']},{4628})
        with self.assertRaisesRegex(ValueError,'REAL_4096'):
            rope8k(N(encode=lambda *a,**k:[1]*512))

    def test_kv_bootstrap_initializes_complete_inherited_canary(self):
        from unittest.mock import patch
        from contextlib import ExitStack
        from kv_rows_product import KVRowsExtension
        base='demoncat.runtime.vllm_ascend.worker_extension.'
        model=N(named_modules=lambda:[('layer'+str(i),N(impl=type('AscendAttentionBackendImpl',(),{})())) for i in range(16)])
        w=N(rank=0,model_runner=N(model=model));actual=dict(tp=2,eager=True,max_num_seqs=1)
        with ExitStack() as stack:
            stack.enter_context(patch(base+'deployment_authorization.configure_deployment_acceptance',return_value=object()))
            stack.enter_context(patch(base+'external_persistent_runtime.install_persistent_runtime'))
            stack.enter_context(patch(base+'external_persistent_runtime.register_persistent_site'))
            stack.enter_context(patch(base+'external_provider.factory_sha256',return_value='a'*64))
            stack.enter_context(patch(base+'deployment_acceptance.observe_deployment',return_value=actual))
            result=KVRowsExtension.demoncat_persistent_example(w,'configure',dict(variants=['row14_int8_token_post']))
        self.assertEqual(result['deployment'],actual)
        self.assertIs(w._v2_full_trace,True)
        self.assertIsNone(w._v2_canary_hook)
        self.assertEqual(w._v2_example_mechanism,'external.row14_int8_token_post')

    def state(self):
        c={k:int(k!='failed') for k in COUNTERS}
        event=dict(c,request_id='r',site='layer.attn',regions=['owned'],non_target_exact=True,changed_elements=1,
            non_target_byte_audit=dict(method='SAME_STREAM_DEVICE_UINT8_EXACT',key_non_target_exact=True,
                value_non_target_exact=True,compared_bytes=[32,32],total_reserved_bytes=128,value_excluded_intervals=[]))
        region=dict(consumed=1,restored=1,failed=0,before_sha256='a'*64,restored_sha256='a'*64,
            after_sha256='b'*64,reference_sha256='b'*64,reference_exact=True,error_within_element_step=True)
        reader=dict(operator='npu::npu_fused_infer_attention_score',request_id='r',device_read_completed=True,
            block_table_position=0,end=32,seq_len=32)
        return dict(owner='provider',failure=None,selected_sites=['layer'+str(i) for i in range(16)],
            events=[event],region_events=[region],readers=[reader],coverage=c,
            recovery=dict(bytes_restored=True,resources_zero=True))

    def test_kv_effect_requires_native_writer_range_real_fia_and_exact_restore(self):
        original=self.state()
        self.assertEqual(row_evidence(original,0,'host')['counts']['applied'],1)
        for bad in ('restore','reference','outside','consumer','range','counts','sites','resources'):
            s=copy.deepcopy(original)
            if bad=='restore':s['region_events'][0]['restored_sha256']='f'*64
            elif bad=='reference':s['region_events'][0]['reference_exact']=False
            elif bad=='outside':s['events'][0]['non_target_byte_audit']['value_non_target_exact']=False
            elif bad=='consumer':s['readers'][0]['device_read_completed']=False
            elif bad=='range':s['readers'][0]['end']=33
            elif bad=='counts':s['coverage']['applied']=2
            elif bad=='sites':s['selected_sites'].pop()
            else:s['recovery']['resources_zero']=False
            with self.subTest(bad=bad),self.assertRaises(ValueError):row_evidence(s,0,'host')

    def test_kv_hit_join_uses_current_request_and_never_fabricates_other_rows(self):
        name='external.row14_int8_token_post';p=N(call_events=[])
        w=N(_demoncat_worker_fault_runtime=N(_leases={name:N(provider=p)}));r=KVHitReader(w,name);r.begin()
        p.call_events.append(self.state()['events'][0]);ids=[dict(request_id='r',logical_request='q',position=0)]
        self.assertEqual(len(r.read(ids)['hits']),1);self.assertEqual(r.read(ids)['hits'],[])
        p.call_events.append(dict(p.call_events[0],request_id='other'))
        with self.assertRaisesRegex(ValueError,'ACTUAL_REQUEST_UNPROVEN'):r.read(ids)

    def test_saturating_reference_does_not_accept_missing_step_proof(self):
        s=self.state();region=s['region_events'][0];region.update(saturation_allowed=True,non_saturation_error_within_step=True,error_within_element_step=False)
        self.assertTrue(row_evidence(s,0,'host')['bytes_restored'])
        region['non_saturation_error_within_step']=False
        with self.assertRaisesRegex(ValueError,'REFERENCE_OR_BYTES'):row_evidence(s,0,'host')

    def test_misdirect_ineligible_is_observed_not_fabricated_as_write(self):
        name='external.row40_cross_block';p=N(call_events=[])
        w=N(_demoncat_worker_fault_runtime=N(_leases={name:N(provider=p)}));r=KVHitReader(w,name)
        event=dict.fromkeys(COUNTERS,0);event.update(observed=1,request_id='r',site='layer.attn',regions=[],source_slot=5,slot_mapping=[5],inapplicable='ROW40_NO_PREVIOUS_OWNED_UNLEASED_SLOT')
        p.call_events.append(event);o=r.read([dict(request_id='r',logical_request='q',position=0)])
        self.assertEqual(o['hits'],[]);self.assertEqual(len(o['ineligible_calls']),1)
        p.call_events.append(dict(event,applied=1))
        with self.assertRaisesRegex(ValueError,'INELIGIBLE_CALL_UNPROVEN'):r.read([dict(request_id='r',logical_request='q',position=1)])
