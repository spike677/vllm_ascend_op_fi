from dataclasses import replace
from unittest.mock import patch
import unittest
import test_persistent_product_host as fixtures
from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import PersistentFaultConfig, ATTRIBUTE
from demoncat.runtime.vllm_ascend.worker_extension.product_cli import choices_from_clients


class PersistentCapabilities(unittest.TestCase):
    setUp=fixtures.PersistentHostTests.setUp
    worker=fixtures.PersistentHostTests.worker
    client=fixtures.PersistentHostTests.client

    def create(self):
        self.spec=replace(self.spec,mechanism='external.row21_param_perturb')
        client=self.client()
        client.config=PersistentFaultConfig('external','row21_param_perturb')
        return client

    def test_real_runtime_two_rank_product_shape_no_grant_or_lease(self):
        client=self.create()
        rows=client.capabilities()
        self.assertEqual(len(rows),2)
        self.assertEqual(len({r['registration_sha256'] for r in rows}),1)
        self.assertTrue(all(len(r['registration_sha256'])==64 and r['mode']=='PRODUCT_ACCEPTANCE_ONLY'
                            and r['product_qualified'] is False and r['admission_record_sha256'] is None for r in rows))
        choices=choices_from_clients({'weight':client})
        self.assertEqual(choices[0]['mechanism'],'external.row21_param_perturb')
        self.assertTrue(all(not w._demoncat_worker_fault_runtime._leases for w in self.workers))

    def test_changed_source_is_not_converted_into_a_new_trusted_digest(self):
        client=self.create();worker=self.workers[1]
        spec,model=getattr(worker,ATTRIBUTE)[self.spec.mechanism]
        getattr(worker,ATTRIBUTE)[self.spec.mechanism]=(replace(spec,source_sha256='0'*64),model)
        with self.assertRaises((RuntimeError,ValueError)):client.capabilities()

    def test_unreviewed_v2_example_has_no_product_range(self):
        client=self.client()
        with self.assertRaisesRegex(RuntimeError,'PRODUCT_CAPABILITY_UNREVIEWED'):client.capabilities()

    def test_explicit_weight_and_kv_names_query_without_permit_or_provider(self):
        from demoncat.runtime.vllm_ascend.worker_extension.persistent_cli_capabilities import NAMES,capability
        weights={'external.row21_param_perturb','external.row12_lm_head_weight','external.row2_faulty_requant','external.row2_param_perturb'}
        kv={'external.row14_'+f+'_'+g+'_'+s for f in ('int8','fp8') for g in ('token','head') for s in ('post','pre_saturating')}
        kv.update(('external.row40_in_block','external.row40_cross_block'))
        self.assertEqual(NAMES,weights|kv)
        for name in sorted(NAMES):
            self.spec=replace(self.spec,mechanism=name,region_kind='persistent_kv' if name in kv else 'persistent_weight')
            client=self.client();client.config=PersistentFaultConfig(*name.split('.',1))
            with patch('demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime.create_persistent_provider',side_effect=AssertionError('query must not create provider')):
                rows=client.capabilities()
            self.assertEqual(len(rows),2)
            for row in rows:
                self.assertEqual(row['mechanism'],name)
                self.assertEqual(row['range'],dict(max_context=1024,max_tokens=4,max_num_seqs=1,single_chunk=True,image_grid=None))
                self.assertFalse(row['product_qualified'])
            for worker in self.workers:
                self.assertFalse(hasattr(worker,'_demoncat_blue_acceptance_permit'))
                self.assertFalse(worker._demoncat_worker_fault_runtime._leases)
                self.assertFalse(worker._demoncat_worker_fault_runtime._tenants)
        for unknown in ('external.row14_unknown','external.row14_int8_token_pre','external.row40_in_block_extra','external.scale'):
            self.assertIsNone(capability(self.workers[0],replace(self.spec,mechanism=unknown)))
