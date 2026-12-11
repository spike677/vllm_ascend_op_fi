import dataclasses,types,unittest
from unittest.mock import patch
import torch
import test_prepared_runtime as fixture
from fault_injection.b3 import quant
from fault_injection.b3.runtime import Runtime
from fault_injection.b3.prepared_runtime import end_frame,pending,clear_after_recovery
from fault_injection.b3.primitives import activation_quant

def setup(handler):
    layers={}
    for site in ('main','indexer'):
        layers[site]=types.SimpleNamespace(weight=torch.tensor([[1,2],[3,4],[-1,2],[3,-2]],dtype=torch.int8),
            weight_scale=torch.tensor([.2,.4]),quant_method=types.SimpleNamespace(quant_method=fixture.AscendW8A8DynamicLinearMethod()))
    r=types.SimpleNamespace(rank=0,owner='owner',generation=1,sequence=1,request_ids=['a','b'],in_step=True,
        mode='daily',contract_store=None,recipe={'kind':'quant','handler':handler},indices={'main':0,'indexer':1},
        counts=torch.zeros((2,3),dtype=torch.int64),pending={},failure=None,acceptance_trace=None,
        permanent_bindings=[],model_device=torch.device('cpu'),weight_pointers={},kv_pointers={},measurement=False,kv_ledger=None)
    r._pin=lambda *a,**kw:Runtime._pin(r,*a,**kw)
    with patch.object(quant,'validated_sites',return_value=layers):quant.install(r)
    plan=dict(producer='main',consumers={'main':'full','indexer':'prefix'})
    r.shared_prepared_sites={s:plan for s in layers}
    return r,layers

class SharedRuntimeTests(unittest.TestCase):
    def setUp(self):self.x=torch.tensor([[-4.,-1.,.5,7.],[2.,3.,-5.,1.]],dtype=torch.bfloat16)
    def test_component_groups_require_source_and_exact_shared_relation(self):
        from fault_injection.b3 import shared_prepared_runtime as shared
        from unittest.mock import Mock
        import hashlib, tempfile
        r,layers=setup('saturation')
        Parent=type('AscendQwen4ExpQSAAttention',(),{})
        Parent.__module__='vllm_ascend.models.qwen4_exp.qsa'
        parent=Parent();parent.fuse_indexer_projection=False
        parent.qkv_proj=layers['main'];parent.indexer=types.SimpleNamespace(index_qk_proj=layers['indexer'])
        for layer in layers.values():layer.quant_method.quant_method.act_quant_type=torch.int8
        model=types.SimpleNamespace(named_modules=lambda:[('renamed.attn',parent),('renamed.attn.main',layers['main']),('renamed.attn.side',layers['indexer'])])
        def prepare_qsa_dynamic_quant():pass
        def qsa_dynamic_quant_prefix():pass
        for function in (prepare_qsa_dynamic_quant,qsa_dynamic_quant_prefix):
            function.__module__='vllm_ascend.models.qwen4_exp.qsa_projection_quant'
        namespace=types.SimpleNamespace(prepare_qsa_dynamic_quant=prepare_qsa_dynamic_quant,qsa_dynamic_quant_prefix=qsa_dynamic_quant_prefix)
        registry=types.SimpleNamespace(source=Mock())
        with tempfile.TemporaryDirectory() as directory:
            from pathlib import Path
            source=Path(directory)/'helper.py';raw=b'# test source identity';source.write_bytes(raw)
            with patch.object(shared.inspect,'getmodule',return_value=namespace),patch.object(shared.inspect,'getsourcefile',return_value=str(source)),patch.object(shared,'HELPER_SHA',hashlib.sha256(raw).hexdigest()):
                groups=shared.groups(model,registry)
                self.assertEqual(groups[0]['consumers'],{'renamed.attn.main':'full','renamed.attn.side':'prefix'})
                registry.source.assert_called_with(Parent,expected=shared.SOURCE_SHA)
                parent.fuse_indexer_projection=True;self.assertEqual(shared.groups(model,registry),[])
                parent.fuse_indexer_projection=False
                with patch.object(shared,'HELPER_SHA','0'*64):
                    with self.assertRaisesRegex(ValueError,'HELPER_SOURCE_CHANGED'):shared.groups(model,registry)
                with self.assertRaisesRegex(ValueError,'SOURCE_PROFILE_REQUIRED'):shared.groups(model,None)

    def test_discovery_checks_each_recipe_before_union(self):
        from fault_injection.b3.shared_prepared_runtime import validate_targets
        plans=[dict(producer='main',consumers={'main':'full','indexer':'prefix'})]
        both=[('main',object()),('indexer',object())]
        for handler in ('saturation','requant','floor','batch','scale_over','scale_transfer'):
            definition=dict(name=handler,kind='quant',handler=handler)
            validate_targets(definition,both,plans)
            for partial in (both[:1],both[1:]):
                with self.assertRaisesRegex(ValueError,'TARGET_COHORT_INCOMPLETE'):
                    validate_targets(definition,partial,plans)
        for kind,handler in (('input','input_gain'),('native_input','input_buffer_swap'),('quant','requant_output')):
            with self.assertRaisesRegex(ValueError,'HANDLER_NOT_ADAPTED'):
                validate_targets(dict(name=kind,kind=kind,handler=handler),both,plans)
        # Ordinary input sites and non-quantized MLP output remain available.
        validate_targets(dict(kind='input',handler='input_gain'),[('unrelated',object())],plans)
        validate_targets(dict(kind='transient',handler='zero'),both[:1],plans)

    def test_shared_recipe_refusal_does_not_leave_partial_targets(self):
        from fault_injection.b3.shared_prepared_runtime import validate_targets,install
        from fault_injection.b3.discovery import record
        plans=[dict(producer='main',consumers={'main':'full','indexer':'prefix'})]
        r=types.SimpleNamespace(target_cache={'bad':[('main',object())],'mlp':[('mlp',object())]},
            catalogue={'bad':{},'mlp':{}},contract_store=None,component_registry=object(),model=object())
        try:validate_targets(dict(name='bad',kind='input',handler='input_gain'),r.target_cache['bad'],plans)
        except ValueError as error:record(r,'bad',error,'recipe_initialization')
        self.assertEqual(set(r.target_cache),{'mlp'})
        self.assertFalse(r.catalogue['bad']['supported'])
        with patch('fault_injection.b3.shared_prepared_runtime.groups',return_value=plans):install(r,{})
        self.assertEqual(r.shared_prepared_sites,{})
        # The final installation guard is retained; no incomplete group can arm.
        with patch('fault_injection.b3.shared_prepared_runtime.groups',return_value=plans):
            with self.assertRaisesRegex(ValueError,'TARGET_COHORT_INCOMPLETE'):install(r,{'main':object()})

    def test_transform_once_reaches_two_qmms_with_prefix(self):
        for handler in ('saturation','requant','floor','batch','scale_over','scale_transfer'):
            with self.subTest(handler=handler):
                r,layers=setup(handler);main=layers['main'];side=layers['indexer']
                q,s=fixture.dynamic(self.x)
                if handler in ('saturation','requant','floor','batch'):q,s=activation_quant(self.x,s,handler)
                elif handler=='scale_over':s=s*64
                else:s=s/256
                expected=fixture.matmul(q,main.weight,main.weight_scale,s)
                with patch.object(fixture,'dynamic',wraps=fixture.dynamic) as dq:
                    packet=main.quant_method.quant_method.prepare_input_for_overlap(main,self.x)
                    actual=main.quant_method.quant_method.apply(main,packet)
                    prefix=dataclasses.replace(packet,quantized=packet.quantized[:1],scale=packet.scale[:1])
                    actual_side=side.quant_method.quant_method.apply(side,prefix)
                    self.assertEqual(dq.call_count,1)
                self.assertTrue(torch.equal(actual,expected));self.assertTrue(torch.equal(actual_side,expected[:1]))
                self.assertEqual(r.counts.tolist(),[[1,1,0],[1,1,0]])
                self.assertEqual(sum(e['kind']=='shared_prepared_produced' for e in r.path_policy_events),1)
                self.assertEqual(sum(e['kind']=='shared_prepared_consumed' for e in r.path_policy_events),2)
                end_frame(r);self.assertEqual(pending(r),0);self.assertIsNone(r.failure)
    def test_missing_consumer_records_failure_and_standard_clear(self):
        r,layers=setup('scale_over');main=layers['main'];p=main.quant_method.quant_method.prepare_input_for_overlap(main,self.x)
        main.quant_method.quant_method.apply(main,p);end_frame(r)
        self.assertEqual(pending(r),1);self.assertEqual(r.counts[0,2].item(),1)
        clear_after_recovery(r);self.assertEqual(pending(r),0)
    def test_post_reader_proof_error_never_replays_operator(self):
        r,layers=setup('scale_over');main=layers['main'];p=main.quant_method.quant_method.prepare_input_for_overlap(main,self.x)
        with patch.object(r.shared_prepared_ledger,'complete',side_effect=ValueError('TEST_PROOF_FAILURE')):
            with patch.object(fixture,'matmul',wraps=fixture.matmul) as qmm:
                result=main.quant_method.quant_method.apply(main,p)
                self.assertEqual(qmm.call_count,1)
        self.assertEqual(tuple(result.shape),(2,2));self.assertEqual(r.counts[0,2].item(),1)
        clear_after_recovery(r)
    def test_single_request_batch_and_disabled_are_transparent(self):
        for active in (True,False):
            r,layers=setup('batch');r.request_ids=['one']
            if not active:r.owner=None
            main=layers['main'];p=main.quant_method.quant_method.prepare_input_for_overlap(main,self.x)
            for layer in layers.values():
                actual=layer.quant_method.quant_method.apply(layer,p)
                self.assertTrue(torch.equal(actual,fixture.matmul(p.quantized,layer.weight,layer.weight_scale,p.scale)))
            self.assertEqual(r.counts.tolist(),[[0,0,0],[0,0,0]]);self.assertEqual(pending(r),0)
    def test_partial_active_cohort_is_rejected_before_transform(self):
        r,layers=setup('saturation');r.indices={'main':0}
        main=layers['main'];p=main.quant_method.quant_method.prepare_input_for_overlap(main,self.x)
        q,s=fixture.dynamic(self.x)
        self.assertTrue(torch.equal(q,p.quantized));self.assertTrue(torch.equal(s,p.scale))
        self.assertEqual(pending(r),0);self.assertEqual(r.counts[0,2].item(),1)

if __name__=='__main__':unittest.main()
