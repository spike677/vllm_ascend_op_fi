import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from demoncat.runtime.vllm_ascend.worker_extension.conv20_binding import VARIANTS
from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
from demoncat.runtime.vllm_ascend.worker_extension.product_request import ProductRequest
from demoncat.runtime.vllm_ascend.worker_extension.continuous_binding import SUPPORTED
from demoncat.runtime.vllm_ascend.worker_extension.product_native import MECHANISMS
from fault_injection.product_contract import PRODUCT_CANDIDATES,request_range

class ConvRoute(unittest.TestCase):
    def test_explicit_names_preserve_native_route_and_never_grant(self):
        worker=NS(model_runner=NS(model=object()))
        for name in VARIANTS:
            fault=FaultConfig(20,name.split('.',1)[1])
            self.assertEqual(fault.mechanism,name)
            self.assertIn(name,SUPPORTED);self.assertIn(name,PRODUCT_CANDIDATES)
            self.assertNotIn(name,MECHANISMS)
            request=ProductRequest(NS(worker=worker,model=worker.model_runner.model,mechanism=name,prompts=((1,2),)),['r'])
            self.assertTrue(request.visual)
            facts=dict(request_count=1,single_chunk=True,fresh_cache=True,speculative=False,lora=False,prompt_embeds=False,prompt_length=20,max_tokens=4,image_count=0,video_count=0)
            self.assertFalse(request_range(facts,visual=request.visual)['eligible'])
        self.assertIn('20.buffer_substitute',MECHANISMS)
        for suffix in ('unknown','bits3'):
            with self.assertRaises(ValueError):FaultConfig(20,'operator_input_precision_transform.'+suffix)

    def test_named_variant_table_has_no_hidden_numeric_default(self):
        self.assertEqual(VARIANTS['20.operator_input_precision_transform'],('precision_bits',8))
        self.assertEqual(set(VARIANTS.values()),{('precision_bits',8),('precision_bits',4),('precision_bits',2),('compute_fp16',None)})

    def test_target_probability_observer_preserves_topk_and_adds_real_ids(self):
        from row38_product import observation_ids
        self.assertEqual(observation_ids([8,7,6],[0,8,124160],248320),[8,7,6,0,124160])
        for bad in ([True],[-1],[248320],None):
            with self.assertRaises(ValueError):observation_ids([0],bad,248320)

    def test_canary_has_no_site_and_never_claims_injection(self):
        from test_product_automatic import ProductCoverageTests
        request=ProductCoverageTests().make(True)
        request.binding.mechanism='20.operator_input_precision_transform'
        request.inject=False;request.site=None
        request.rows=[dict(finite=True,hidden='a',logits='b')]
        result=request.collect()
        self.assertNotIn('conv_precision_effect',result)
        self.assertEqual(result['coverage']['applied'],0)
        self.assertTrue(result['all_finite'])

    def test_operand_counts_distinct_from_output_counts(self):
        import torch
        from fault_injection.sites.conv_precision import ConvPrecisionSite
        from fault_injection.engines.region_lease import RegionLeases
        from test_external_vision import Visual
        with torch.inference_mode():
            model=torch.nn.Module();model.visual=Visual()
            leases=RegionLeases('a',1,stream=lambda:0,complete=lambda s:None)
            site=ConvPrecisionSite(model,NS(input_batch=NS(req_ids=['r'])),fault=True,region_leases=leases,variant='precision_bits',bits=2,operand_counts=True)
            site.install();model.visual(torch.tensor([.1,.5,.8,1.,.2,.3,.4,.7],dtype=torch.bfloat16).reshape(1,1,2,2,2));site.finish_forward();site.close()
            event=site.events[0]
            self.assertEqual(event['changed_elements'],event['input_changed_elements']+event['weight_changed_elements'])
            self.assertIn('output_changed_elements',event)
            self.assertEqual(leases.count(),0)

    def test_public_attach_validates_visual_source_not_text_limits(self):
        from demoncat.runtime.vllm_ascend.worker_extension.continuous_binding import install_continuous_binding
        worker=NS(model_runner=NS(model=object()))
        with patch('demoncat.runtime.vllm_ascend.worker_extension.external_provider.external_site',return_value=None), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.continuous_vision17.validate_visual_model',side_effect=RuntimeError('VISUAL_SOURCE_CHECK_REACHED')) as visual, \
             patch('demoncat.runtime.vllm_ascend.worker_extension.continuous_model.validate_continuous_model',side_effect=AssertionError('TEXT_GATE_USED')):
            for mechanism in VARIANTS:
                with self.assertRaisesRegex(RuntimeError,'VISUAL_SOURCE_CHECK_REACHED'):
                    install_continuous_binding(worker,mechanism=mechanism,prompts=[[1,2]],group_contract={})
            self.assertEqual(visual.call_count,4)
