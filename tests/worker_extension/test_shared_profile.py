import unittest
from types import SimpleNamespace as N
from unittest.mock import patch
from shared_profile_control import SharedProfileExtension,idle


class SharedProfile(unittest.TestCase):
    def test_entry_census_checks_all_49_names_and_exact_ranges_without_granting_qualification(self):
        import tempfile,json
        from pathlib import Path
        from entry_census import census,check_caps,expected_range
        from profile_plan import PROFILES
        self.assertEqual([len(v) for v in PROFILES.values()],[36,9,2,1,1])
        for profile,names in PROFILES.items():
            caps=[dict(mechanism=names[0],mode='PRODUCT_ACCEPTANCE_ONLY',product_qualified=False,
                       registration_sha256='a'*64,range=expected_range(profile))]*2
            self.assertTrue(check_caps(caps,names[0],profile))
            with self.assertRaises(ValueError):check_caps([dict(c,range={}) for c in caps],names[0],profile)
            with self.assertRaises(ValueError):check_caps([dict(c,registration_sha256=None) for c in caps],names[0],profile)
        profile='text_1024_tokens16';names=PROFILES[profile]
        def factory(name):
            caps=[dict(mechanism=name,mode='PRODUCT_ACCEPTANCE_ONLY',product_qualified=False,
                       registration_sha256='a'*64,range=expected_range(profile))]*2
            if name==names[0]:caps=[dict(c,range={}) for c in caps]
            return N(members=[dict(rank=r) for r in (0,1)],capabilities=lambda:caps)
        audit=lambda:[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0,permit_present=False) for r in (0,1)]
        with tempfile.TemporaryDirectory() as td,patch('dcat_smoke.run',return_value={'status':'READ_ONLY_ENTRY_PASSED'}) as cli:
            result=census(None,Path(td),profile,{n:lambda n=n:factory(n) for n in names},audit)
            self.assertEqual([r['status'] for r in result['entries']],['GAP','PASSED'])
            self.assertFalse(result['qualification_granted']);self.assertTrue(result['no_enable'])
            self.assertEqual(cli.call_count,1);self.assertTrue(cli.call_args.kwargs['read_only'])
            self.assertEqual(json.loads((Path(td)/'entry-census.json').read_text())['status'],'GAPS_FOUND')

    def worker(self):return N(rank=0,model_runner=N(model=N()))

    def test_text_profile_preserves_exact_config_names_and_rejects_other_schedulers(self):
        from shared_profile_sites import text_descriptors,config_for
        persistent={'external.row21_param_perturb':object()}
        names=['18.api_half','22.wrong_row','external.row21_param_perturb','external.row24_exponential_noise','10.qmm_pertoken_scale_gain']
        descriptors=text_descriptors(names,persistent)
        for name in names:self.assertEqual(config_for(name,descriptors[name]).mechanism,name)
        for name in ('17.spatial_padding','external.row38_entry_int8','quant.batch_shared_scale','external.row6_rope_clip4096','external.conv3d_output_gain'):
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'SEPARATE_SCHEDULER'):
                text_descriptors([name],persistent)
        with self.assertRaisesRegex(ValueError,'DISTINCT_TEXT'):text_descriptors(['18.api_half']*2,persistent)

    def test_vision_and_communication_profiles_cannot_borrow_text_qualification(self):
        from shared_profile_sites import serial_descriptors,config_for
        comm=['external.row38_entry_int8','external.row38_hccl_int8']
        d=serial_descriptors(comm,{},'text_1024_tokens16')
        self.assertIsNot(d[comm[0]][1],d[comm[1]][1])
        for name in comm:self.assertEqual(config_for(name,d[name]).mechanism,name)
        vision=['17.spatial_padding','32.conv3d_input_e4m3range_fakequant','20.operator_input_precision_transform.bits2']
        d=serial_descriptors(vision,{},'vision_deterministic_64_tokens4')
        for name in vision:self.assertEqual(config_for(name,d[name]).mechanism,name)
        for names,profile in [(comm,'vision_deterministic_64_tokens4'),(vision,'text_1024_tokens16'),(['18.api_half'],'text_1024_tokens16')]:
            with self.assertRaisesRegex(ValueError,'PROFILE_MISMATCH'):serial_descriptors(names,{},profile)
        with self.assertRaisesRegex(ValueError,'PROFILE_NOT_ADAPTED'):serial_descriptors(['18.api_half'],{},'batch8')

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
        for failure in ('lease','owner','census','binding','runner','observer','boundary','kv_provider','kv_ticket'):
            w=self.worker();rpc(w,'initialize',{});w._suite_mechanisms=('18.api_half',);w._suite_persistent=set()
            r=w._demoncat_worker_fault_runtime
            if failure=='lease':r._leases['other']=object()
            elif failure=='owner':r._tenants['other']=object()
            elif failure=='census':r._census=object()
            elif failure=='binding':w._demoncat_continuous_bindings={'other':object()}
            elif failure=='runner':w.model_runner.execute_model=lambda:None
            elif failure=='observer':w._effect_raw=object()
            elif failure=='kv_provider':w._v2_active_kv_provider=object()
            elif failure=='kv_ticket':w._v2_page_tickets={'request':'generation'}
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

    def test_cross_process_or_resume_selection_keeps_full_configuration(self):
        from shared_profile_sites import selected_run
        names=['18.api_half','22.wrong_row','external.row21_param_perturb']
        self.assertEqual(selected_run(names),names)
        self.assertEqual(selected_run(names,[names[2],names[0]]),[names[0],names[2]])
        self.assertEqual(len(names),3)
        for requested in ([],[names[0],names[0]],['unknown']):
            with self.assertRaises(ValueError):selected_run(names,requested)
