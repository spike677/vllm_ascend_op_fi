"""Regression for the authorized narrow 16-token external range."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest
from fault_injection.product_contract import request_range
from demoncat.runtime.vllm_ascend.worker_extension.external_provider import (
    ExternalSite, register_external_site, factory_sha256, external_capabilities, external_site)
from demoncat.runtime.vllm_ascend.worker_extension.external_request_range import generation_limit
from demoncat.runtime.vllm_ascend.worker_extension.product_request import ProductRequest
from demoncat.runtime.vllm_ascend.worker_extension.product_binding import product_binding_rpc


def factory(*args, **kwargs):
    raise AssertionError('registration must be inert')


class ExternalRangeTests(unittest.TestCase):
    def setUp(self):
        self.model=object();self.worker=NS(model_runner=NS(model=self.model))
        self.actual={'tp':2, 'model_config_sha256':'a'*64}
        self.authority=NS(source='BLUE_COMBINATION',authorize_operator=lambda p,a:p=='trusted')
        self.spec=ExternalSite('external.row38_entry_int8',factory,factory_sha256(factory),self.actual,max_generation_tokens=16)
        for p in [patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization.authority_for',return_value=self.authority),
                  patch('demoncat.runtime.vllm_ascend.worker_extension.product_binding.authority_for',return_value=self.authority),
                  patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance.observe_deployment',return_value=self.actual)]:
            p.start();self.addCleanup(p.stop)

    def install(self,spec=None):
        return register_external_site(self.worker,spec or self.spec,authority=self.authority,operator='trusted')

    def facts(self,**change):
        return dict(dict(request_count=1,single_chunk=True,fresh_cache=True,speculative=False,lora=False,prompt_embeds=False,prompt_length=362,max_tokens=16,image_count=0,video_count=0),**change)

    def test_old_range_stays_four(self):
        self.assertEqual(request_range(self.facts())['reasons'],['GENERATION_OUTSIDE_VALIDATED_1_TO_4'])
        self.assertTrue(request_range(self.facts(max_tokens=4))['eligible'])
        self.assertEqual(generation_limit(replace(self.spec,max_generation_tokens=4)),4)

    def test_explicit_limit_retained_and_reported_without_qualification(self):
        self.assertFalse(self.install()['qualification_granted'])
        self.assertEqual(external_site(self.worker,self.spec.mechanism,validate=True).max_generation_tokens,16)
        self.assertEqual(external_capabilities(self.worker)[0]['max_generation_tokens'],16)
        self.assertFalse(external_capabilities(self.worker)[0]['qualification_granted'])

    def test_other_names_stages_regions_and_invalid_types_rejected(self):
        for changes in [dict(mechanism='external.example'),dict(stage='sampler'),dict(stage='vision'),dict(region_kind='persistent_kv'),dict(max_generation_tokens=True),dict(max_generation_tokens=32)]:
            with self.subTest(changes=changes),self.assertRaises(RuntimeError):self.install(replace(self.spec,**changes))
        self.assertFalse(hasattr(self.worker,'_demoncat_external_product_sites'))

    def test_source_and_deployment_checks_not_bypassed(self):
        for changes in [dict(source_sha256='0'*64),dict(expected_deployment={'tp':2})]:
            with self.subTest(changes=changes),self.assertRaises(RuntimeError):self.install(replace(self.spec,**changes))

    def test_sixteen_does_not_relax_other_range_limits(self):
        self.assertTrue(request_range(self.facts(),max_generation_tokens=16)['eligible'])
        for change in [dict(max_tokens=17),dict(max_tokens=True),dict(prompt_length=1009),dict(single_chunk=False),dict(request_count=2),dict(image_count=1),dict(fresh_cache=False)]:
            with self.subTest(change=change):self.assertFalse(request_range(self.facts(**change),max_generation_tokens=16)['eligible'])
        self.assertFalse(request_range(self.facts(),max_generation_tokens=32)['eligible'])

    def test_actual_request_selects_only_registered_range(self):
        self.install()
        binding=NS(worker=self.worker,model=self.model,prompts=[],mechanism=self.spec.mechanism)
        self.assertEqual(ProductRequest(binding,['live-id']).max_generation_tokens,16)
        binding.mechanism='18.api_half'
        self.assertEqual(ProductRequest(binding,['live-id']).max_generation_tokens,4)
        binding.mechanism='external.not_registered'
        with self.assertRaises((AttributeError,RuntimeError)):ProductRequest(binding,['live-id'])

    def test_profile_cannot_choose_limit_and_capability_is_honest(self):
        self.install()
        self.worker._demoncat_product_profiles={'row38':dict(mechanism=self.spec.mechanism,mode='PRODUCT_ACCEPTANCE_ONLY',canary_prompts=[])}
        # Capabilities require the same trusted authority as all other control calls.
        with patch('demoncat.runtime.vllm_ascend.worker_extension.product_session_identity.authority_for',return_value=self.authority),patch('demoncat.runtime.vllm_ascend.worker_extension.product_session_identity.observe_deployment',return_value=self.actual):
            report=product_binding_rpc(self.worker,'capabilities',dict(operator='trusted',profile='row38'))
        self.assertEqual(report['range']['max_tokens'],16)

if __name__=='__main__':unittest.main()
