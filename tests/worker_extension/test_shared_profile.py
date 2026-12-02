import unittest
from types import SimpleNamespace as N
from unittest.mock import patch
from shared_profile_control import SharedProfileExtension,idle


class SharedProfile(unittest.TestCase):
    def worker(self):return N(rank=0,model_runner=N(model=N()))

    def test_initialization_is_once_before_runtime_and_keeps_authority(self):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for
        w=self.worker();rpc=SharedProfileExtension.suite_control
        result=rpc(w,'initialize',{})
        self.assertEqual(result['leases'],0);runtime=w._demoncat_worker_fault_runtime;authority=authority_for(w)
        for repeat in ({},{'reset':True}):
            with self.assertRaisesRegex(ValueError,'BEFORE_FIRST_PRODUCT_RPC'):rpc(w,'initialize',repeat)
        self.assertIs(runtime,w._demoncat_worker_fault_runtime);self.assertIs(authority,authority_for(w))

    def test_selection_cannot_erase_previous_owner_or_observation(self):
        rpc=SharedProfileExtension.suite_control
        for failure in ('lease','owner','census','binding','runner','observer','boundary'):
            w=self.worker();rpc(w,'initialize',{});w._suite_mechanisms=('18.api_half',);w._suite_persistent=set()
            r=w._demoncat_worker_fault_runtime
            if failure=='lease':r._leases['other']=object()
            elif failure=='owner':r._tenants['other']=object()
            elif failure=='census':r._census=object()
            elif failure=='binding':w._demoncat_continuous_bindings={'other':object()}
            elif failure=='runner':w.model_runner.execute_model=lambda:None
            elif failure=='observer':w._effect_raw=object()
            else:w._v2_example_boundary=dict(accepting=True,inflight=0)
            with self.subTest(failure=failure),self.assertRaises(ValueError):rpc(w,'select',dict(mechanism='18.api_half'))
            self.assertFalse(hasattr(w,'_suite_active'))

    def test_all_profiles_configured_once_without_replacing_runtime(self):
        w=self.worker();rpc=SharedProfileExtension.suite_control;rpc(w,'initialize',{})
        runtime=w._demoncat_worker_fault_runtime
        options=dict(mechanisms=['18.api_half','22.wrong_row'],censuses=[],canary_tokens=[1,2],native_library=None,native_sha256=None)
        base='demoncat.runtime.vllm_ascend.worker_extension.'
        with patch(base+'deployment_acceptance.observe_deployment',return_value=dict(tp=2,eager=True,max_num_seqs=1)):
            value=rpc(w,'configure',options)
        self.assertEqual(set(w._demoncat_product_profiles),set(options['mechanisms']))
        self.assertEqual(value['status'],'CONFIGURED_NOT_QUALIFIED')
        for name in options['mechanisms']:self.assertEqual(rpc(w,'select',dict(mechanism=name))['mechanism'],name)
        self.assertIs(w._demoncat_worker_fault_runtime,runtime)
        with self.assertRaisesRegex(ValueError,'EXACTLY_ONCE'):rpc(w,'configure',options)
        with self.assertRaisesRegex(ValueError,'NOT_CONFIGURED'):rpc(w,'select',dict(mechanism='unreviewed'))

    def test_unmapped_query_route_cannot_be_inferred_from_display_name(self):
        from shared_profile_sites import resolve
        from demoncat.runtime.vllm_ascend.worker_extension.approved_external_names import canonical_name
        if canonical_name('external.row28_legal_query32_proxy')=='28.fia.query_partition_proxy':
            self.assertEqual(resolve('28.fia.query_partition_proxy',{})[0],'external')
        else:
            with self.assertRaisesRegex(ValueError,'CANONICAL_ROUTE_NOT_APPROVED'):
                resolve('28.fia.query_partition_proxy',{})
        with self.assertRaisesRegex(ValueError,'NOT_ADAPTED'):resolve('99.not_reviewed',{})
