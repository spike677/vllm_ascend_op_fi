import inspect,unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.product_contract import request_range
from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalSite,register_external_site,factory_sha256,external_site
from demoncat.runtime.vllm_ascend.worker_extension.product_request import ProductRequest
from demoncat.runtime.vllm_ascend.worker_extension.product_binding import product_binding_rpc
from fault_injection.sites.collective38 import Collective38Site as Entry
from fault_injection.sites.collective38_native import Collective38Site as Native
import test_external_provider as fixture
import test_external_persistent_runtime as persistent_fixture
from demoncat.runtime.vllm_ascend.worker_extension import external_persistent_runtime as v2
from kv_rows_provider import Row14Provider
from kv_misdirect_provider import Row40Provider
from kv_rows_product import ROW14_VARIANTS,ROW40_VARIANTS

class LegacyRangeTests(unittest.TestCase):
    setUp=fixture.ExternalProviderTests.setUp
    install=fixture.ExternalProviderTests.install
    def test_original_external_spec_has_no_new_keyword(self):
        self.assertNotIn('max_generation_tokens',inspect.signature(ExternalSite).parameters)
        with self.assertRaises(TypeError):ExternalSite('external.test',Entry,factory_sha256(Entry),self.actual,max_generation_tokens=4)
    def test_real_row38_factories_registered_on_legacy_path(self):
        for name,factory in [('external.row38_entry_int8',Entry),('external.row38_hccl_int8',Native)]:
            spec=ExternalSite(name,factory,factory_sha256(factory),self.actual)
            self.install(spec)
            self.assertIs(external_site(self.worker,name,validate=True).factory,factory)
            binding=NS(worker=self.worker,model=self.worker.model_runner.model,prompts=[],mechanism=name)
            request=ProductRequest(binding,['live-id']);self.assertFalse(request.visual)
            self.worker._demoncat_product_profiles={name:dict(mechanism=name,mode='PRODUCT_ACCEPTANCE_ONLY',canary_prompts=[])}
            with patch('demoncat.runtime.vllm_ascend.worker_extension.product_binding.authority_for',return_value=self.authority):
                caps=product_binding_rpc(self.worker,'capabilities',dict(operator='trusted',profile=name))
            self.assertEqual(caps['range']['max_tokens'],4)
            self.assertFalse(caps['product_qualified'])
    def test_four_allowed_five_and_sixteen_refused(self):
        facts=dict(request_count=1,single_chunk=True,fresh_cache=True,speculative=False,lora=False,prompt_embeds=False,prompt_length=362,max_tokens=4,image_count=0,video_count=0)
        self.assertTrue(request_range(facts)['eligible'])
        for n in (5,16):self.assertIn('GENERATION_OUTSIDE_VALIDATED_1_TO_4',request_range(dict(facts,max_tokens=n))['reasons'])

class PersistentFactoriesTests(unittest.TestCase):
    setUp=persistent_fixture.PersistentRuntimeTests.setUp
    worker=persistent_fixture.PersistentRuntimeTests.worker
    def test_all_ten_kv_variants_register_without_four_shared_edits(self):
        for variant in ROW14_VARIANTS+ROW40_VARIANTS:
            factory=Row14Provider if variant.startswith('row14') else Row40Provider
            self.spec=v2.PersistentSite('external.'+variant,'persistent_kv',factory,v2.factory_sha256(factory),self.actual)
            w=self.worker(0)
            self.assertIs(getattr(w,v2.ATTRIBUTE)[self.spec.mechanism][0].factory,factory)

if __name__=='__main__':unittest.main()
