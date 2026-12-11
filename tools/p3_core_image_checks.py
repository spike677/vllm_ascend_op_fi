"""Installed-only base checks plus P3 core tests without archived local fixtures."""
import importlib.util,json,sys,time,unittest
from pathlib import Path

TESTS=('test_qsa_state_reset','test_scope_batch1','test_shared_prepared','test_shared_prepared_runtime','test_rpc_integer_effects','test_kv_slot_access','test_b3_kv_framework','test_v2_sampling_boundary','test_component_registry','test_request_state_recovery','test_request_state_reset','test_recovery_ladder','test_worker_receipts','test_window_recovery','test_window_validation','test_reviewed_component_readers','test_model_roles','test_p3_role_observations','test_p3_role_trial','test_p3_effect_routes',
 'test_p3_role_binding.BindingTests.test_three_sources_same_object_and_no_validation_grant',
 'test_p3_role_binding.BindingTests.test_renamed_norm_is_discovered_and_ambiguous_candidates_not_selected',
 'test_p3_role_binding.BindingTests.test_json_cannot_assert_pass_or_select_foreign_layer_or_wrong_geometry',
 'test_p3_role_binding.BindingTests.test_renamed_activation_is_discovered_without_expert_fallback',
 'test_p3_role_binding.BindingTests.test_quant_json_cannot_bypass_layout_and_int8_is_not_enough')

def main(root):
    root=Path(root);spec=importlib.util.spec_from_file_location('base_daily_image_checks',Path(__file__).with_name('base_daily_image_checks.py'))
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    try:base.main(root)
    except SystemExit as result:
        if result.code:raise
    start=time.monotonic();report=json.loads((root/'no-device.json').read_bytes())
    selected=list(TESTS)
    for module in ('test_matmul_sample','test_matmul_transport','test_composition_prediction','test_v3_generated_wiring',
                   'test_dense_mlp_protocol','test_paged_kv_protocol','test_head_protocol','test_sampling_protocol',
                   'test_variant_composition','test_native_kv_protocol','test_last_projection_protocol',
                   'test_control_topology','test_mla_reader_reset','test_mla_new_reader','test_mla_new_reset','test_mla_norm_protocol','test_v2_v3_join','test_glm51_v3_join','test_v41_v3_join','test_mla_weight_protocol','test_mla_module_protocol','test_collective_protocol','test_mla_local_protocol','test_qwen_hc_protocol','test_qwen_qsa_protocol','test_runtime_composition_identity','test_prefix_cache_control','test_kv_frame_proof','test_inject_proof','test_kv_request_rows','test_kv_slot_ownership','test_kv_batch_writer','test_kv_misdirect_binding','test_kv_misdirect_join','test_r1_path_restrictions','test_runtime_candidate','test_qwen_attention_protocol','test_native_row26_fragment','test_native_row26_observer','test_native_row26_contracts','test_030_runtime_paths'):
        if (root/'source/experiments/v11_20261206'/ (module+'.py')).is_file():selected.append(module)
    if (root/'source/experiments/b3_full_20261205/test_row26.py').is_file():selected.append('test_row26')
    suite=unittest.defaultTestLoader.loadTestsFromNames(selected);result=unittest.TextTestRunner(verbosity=2).run(suite)
    report['p3_core']=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        seconds=time.monotonic()-start,test_selection=selected,archive_replay_scope='already covered locally; not copied into installed image')
    if not result.wasSuccessful() or result.skipped:report['status']='FAILED'
    report['source_imports'].update({n:getattr(m,'__file__',None) for n,m in sys.modules.items()
        if n.startswith(('fault_injection.','dcatpfi_tools.','demoncat.')) and getattr(m,'__file__',None) and root in Path(m.__file__).resolve().parents})
    if report['source_imports']:report['status']='FAILED'
    (root/'no-device.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],base_tests=report['tests'],p3_core=report['p3_core'])))
    raise SystemExit(report['status']!='PASSED')
if __name__=='__main__':main(sys.argv[1])
