# Full CPU comparison

{
  "baseline": {
    "passed": 3927,
    "failures": 18,
    "errors": 52,
    "skipped": 9,
    "tests_run": 4001,
    "discovered_tests": 4006
  },
  "candidate_raw": {
    "passed": 3938,
    "failures": 20,
    "errors": 53,
    "skipped": 9,
    "tests_run": 4015,
    "discovered_tests": 4020
  },
  "new_raw_results": [
    {
      "id": "worker_extension.test_continuous_contract.ContinuousContractTests.test_scope_and_plans",
      "kind": "failures",
      "resolved_by_focused_test": true
    },
    {
      "id": "worker_extension.test_core_discovery.RegistryTests.test_inventory_retains_history_but_fault25_has_no_rpc_route",
      "kind": "failures",
      "resolved_by_focused_test": true
    },
    {
      "id": "worker_extension.test_product_scope.ProductScopeTests.test_pure_catalog_and_fresh_status_do_not_claim_live_admission",
      "kind": "errors",
      "resolved_by_focused_test": true
    }
  ],
  "unresolved_new_results": [],
  "final_focused": {
    "tests": 33,
    "passed": 31,
    "skipped": 2
  },
  "full_suite_passed": false,
  "notes": [
    "Same isolated-module runner and no-device environment. Counts include subtests and discovery failures; use raw case IDs, not subtraction alone.",
    "Old failures retained, not silently skipped."
  ]
}

## Baseline failure/error inventory

Classification is diagnostic, not permission to skip. Missing release files/.git reflect this CPU snapshot; native compile/import/deployment failures require their original environments.

- failures 1: `test_capabilities.CapabilityScopeTests.test_audit_covers_catalog_and_scopes_proof_to_real_sources` — pre-existing assertion/contract.
  `AssertionError: 19 != 18`
- failures 2: `test_capabilities.CapabilityScopeTests.test_every_remaining_variant_has_explicit_non_inherited_scope` — pre-existing assertion/contract.
  `AssertionError: 17 != 16`
- failures 3: `test_catalog_cli.CatalogCliTests.test_catalog_has_no_torch_or_model_side_effects` — pre-existing assertion/contract.
  `+ 15`
- failures 4: `test_catalog_cli.CatalogCliTests.test_export_is_json_and_cannot_replace_existing_evidence` — pre-existing assertion/contract.
  `AssertionError: 17 != 15`
- failures 5: `test_coverage_planning.CoveragePlanningTests.test_catalog_map_and_no_global_opening` — pre-existing assertion/contract.
  `AssertionError: 19 != 18`
- failures 6: `test_output39_original_native_source.OriginalSourceTests.test_frozen_old_mutation_transfer_and_recovery_bodies (name='dcat_pw_open')` — pre-existing assertion/contract.
  `+ aa413569aca4fd897dad3f4de49dd495d95ff7d1eb9ac4bfa90eb5579eb9abc8`
- failures 7: `test_overnight_evidence_contract.CapabilityAuditTests.test_seventeen_distinct_semantics_and_no_inherited_execution_authority` — pre-existing assertion/contract.
  `'18.variance_under4'`
- failures 8: `test_quant_group_isolation_linux.QuantMappedElfTests.test_symbol_owner_and_managed_modes_without_basename_assumptions (case='old_first')` — pre-existing assertion/contract.
  `fault_injection.core.UnsupportedCall: QUANT_MAPPED_FILE_IDENTITY_CHANGED`
- failures 9: `test_quant_group_isolation_linux.QuantMappedElfTests.test_symbol_owner_and_managed_modes_without_basename_assumptions (case='group_first')` — pre-existing assertion/contract.
  `fault_injection.core.UnsupportedCall: QUANT_MAPPED_FILE_IDENTITY_CHANGED`
- failures 10: `test_quant_group_isolation_linux.QuantMappedElfTests.test_symbol_owner_and_managed_modes_without_basename_assumptions (case='cached_old_object')` — pre-existing assertion/contract.
  `fault_injection.core.UnsupportedCall: QUANT_MAPPED_FILE_IDENTITY_CHANGED`
- failures 11: `worker_extension.test_kv41_task.KV41TaskTests.test_advance_without_request_query_cannot_make_completion` — pre-existing assertion/contract.
  `AssertionError: <demoncat.runtime.vllm_ascend.worker_extension.postwrite41.Postwrite41WorkerProvider object at 0xffff1395e630> is not None`
- failures 12: `worker_extension.test_kv41_task.KV41TaskTests.test_changed_health_is_not_recovery_and_retry_does_not_repeat_fault` — pre-existing assertion/contract.
  `AssertionError: <demoncat.runtime.vllm_ascend.worker_extension.postwrite41.Postwrite41WorkerProvider object at 0xffff1395e630> is not None`
- failures 13: `worker_extension.test_kv41_task.KV41TaskTests.test_fault_requires_actual_off_and_unhooked_health` — pre-existing assertion/contract.
  `AssertionError: <demoncat.runtime.vllm_ascend.worker_extension.postwrite41.Postwrite41WorkerProvider object at 0xffff1395e630> is not None`
- failures 14: `worker_extension.test_kv41_task.KV41TaskTests.test_later_root_hook_cannot_qualify_intermediate_output` — pre-existing assertion/contract.
  `AssertionError: <demoncat.runtime.vllm_ascend.worker_extension.postwrite41.Postwrite41WorkerProvider object at 0xffff1395e630> is not None`
- failures 15: `worker_extension.test_kv41_task.KV41TaskTests.test_missing_ordinary_binding_and_permit_do_not_admit` — pre-existing assertion/contract.
  `AssertionError: <demoncat.runtime.vllm_ascend.worker_extension.postwrite41.Postwrite41WorkerProvider object at 0xffff1395e630> is not None`
- failures 16: `worker_extension.test_kv41_tp2.KV41TP2Tests.test_guard_has_no_native_write_and_all_phases_recover` — pre-existing assertion/contract.
  `AssertionError: <class 'demoncat.runtime.vllm_ascend.worker_extension.providers.fault41.Fault41ServingProvider'> is not <class 'demoncat.runtime.vllm_ascend.worker_extension.kv41_tp2.TP2KV41TaskProvider'>`
- failures 17: `worker_extension.test_kv41_tp2.KV41TP2Tests.test_injector_actual_native_effect_and_recovery` — pre-existing assertion/contract.
  `AssertionError: <demoncat.runtime.vllm_ascend.worker_extension.postwrite41.Postwrite41WorkerProvider object at 0xfffd05de6cf0> is not None`
- failures 18: `worker_extension.test_kv41_tp2.KV41TP2Tests.test_roles_cannot_precede_calibration_or_use_wrong_request` — pre-existing assertion/contract.
  `AssertionError: <demoncat.runtime.vllm_ascend.worker_extension.postwrite41.Postwrite41WorkerProvider object at 0xfffd05de6cf0> is not None`
- errors 1: `unittest.loader._FailedTest.worker_extension.test_new_stack_rope22` — environment/import or isolated-module dependency.
  `RuntimeError: Only a single TORCH_LIBRARY can be used to register the namespace dcat_fixture_fused22; please put all of your definitions in a single TORCH_LIBRARY block.  If you were trying to specify implementations, consider using TORCH_LIBRARY_IMPL (which can be duplicated).  If you really intended to define operators for a single namespace in a distributed way, you can use TORCH_LIBRARY_FRAGME`
- errors 2: `unittest.loader._FailedTest.worker_extension.test_quant_embedding_rows` — environment/import or isolated-module dependency.
  `RuntimeError: Only a single TORCH_LIBRARY can be used to register the namespace cpu_quant_embedding_rows; please put all of your definitions in a single TORCH_LIBRARY block.  If you were trying to specify implementations, consider using TORCH_LIBRARY_IMPL (which can be duplicated).  If you really intended to define operators for a single namespace in a distributed way, you can use TORCH_LIBRARY_FR`
- errors 3: `unittest.loader._FailedTest.worker_extension.test_quant_group_c1` — environment/import or isolated-module dependency.
  `RuntimeError: Only a single TORCH_LIBRARY can be used to register the namespace cpu_quant_group_c1; please put all of your definitions in a single TORCH_LIBRARY block.  If you were trying to specify implementations, consider using TORCH_LIBRARY_IMPL (which can be duplicated).  If you really intended to define operators for a single namespace in a distributed way, you can use TORCH_LIBRARY_FRAGMENT`
- errors 4: `unittest.loader._FailedTest.worker_extension.test_quant_routed_frames_review` — environment/import or isolated-module dependency.
  `RuntimeError: Only a single TORCH_LIBRARY can be used to register the namespace cpu_quant_route_frames; please put all of your definitions in a single TORCH_LIBRARY block.  If you were trying to specify implementations, consider using TORCH_LIBRARY_IMPL (which can be duplicated).  If you really intended to define operators for a single namespace in a distributed way, you can use TORCH_LIBRARY_FRAG`
- errors 5: `unittest.loader._FailedTest.worker_extension.test_quant_token_routes` — environment/import or isolated-module dependency.
  `RuntimeError: Only a single TORCH_LIBRARY can be used to register the namespace cpu_quant_integer_routes; please put all of your definitions in a single TORCH_LIBRARY block.  If you were trying to specify implementations, consider using TORCH_LIBRARY_IMPL (which can be duplicated).  If you really intended to define operators for a single namespace in a distributed way, you can use TORCH_LIBRARY_FR`
- errors 6: `unittest.loader._FailedTest.worker_extension.test_writer26_public_return` — environment/import or isolated-module dependency.
  `RuntimeError: Tried to register an operator (npu::npu_fused_infer_attention_score(Tensor query, Tensor key, Tensor value) -> (Tensor, Tensor)) with the same name and overload name multiple times. Each overload's schema should only be registered with a single call to def(). Duplicate registration: registered at /work/tests/worker_extension/test_writer26_public_return.py:23. Original registration: r`
- errors 7: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 8: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 9: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 10: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 11: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 12: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 13: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 14: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 15: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 16: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 17: `unittest.loader._FailedTest.test_arch22_normal_repeat_review` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'arch22_normal_bridge_evidence'`
- errors 18: `test_output39_original_native_source.OriginalSourceTests.test_actual_native_implementation_on_explicit_host_only_acl_stubs` — native compiler/runtime environment.
  `subprocess.CalledProcessError: Command '['/usr/bin/g++', '-std=c++17', '-pthread', '-Wall', '-Wextra', '-Werror', '-I/tmp/dcat39-original-cpu-2z971574', '/work/fault_injection/native_adapters/postwrite/test_original_snapshot.cpp', '-o', '/tmp/dcat39-original-cpu-2z971574/test-original.exe']' returned non-zero exit status 1.`
- errors 19: `test_overnight_evidence_contract.CapabilityAuditTests.test_source_hashes_bind_actual_baseline_not_mutable_working_tree` — snapshot missing release/history artifact.
  `subprocess.CalledProcessError: Command '['git', '-C', '/work', 'show', 'bfdd6abc1adb5d08b034db7a96ec97ffbec0b9bf:docs/unified_fault_inventory.md']' returned non-zero exit status 128.`
- errors 20: `test_overnight_model_environment.ModelIdentityTests.test_actual_moe_and_mla_models_keep_roles_and_cpu_recovery (name='qwen3_moe')` — native compiler/runtime environment.
  `ImportError: libascend_hal.so: cannot open shared object file: No such file or directory`
- errors 21: `test_overnight_model_environment.ModelIdentityTests.test_actual_moe_and_mla_models_keep_roles_and_cpu_recovery (name='deepseek_v3_mla_moe')` — native compiler/runtime environment.
  `ImportError: libascend_hal.so: cannot open shared object file: No such file or directory`
- errors 22: `test_overnight_model_environment.ModelIdentityTests.test_checkpoint_title_is_not_architecture_identity` — native compiler/runtime environment.
  `ImportError: libascend_hal.so: cannot open shared object file: No such file or directory`
- errors 23: `test_rc2_handoff.Rc2SupplementTests.test_permit_sha_is_actual_frozen_source_review_not_release_manifest` — snapshot missing release/history artifact.
  `FileNotFoundError: [Errno 2] No such file or directory: '/work/releases/demoncatpfi-yellow-rc2-20261119/source-review.json'`
- errors 24: `unittest.loader._FailedTest.test_worker_extension_providers` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 25: `unittest.loader._FailedTest.test_worker_extension_providers` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 26: `unittest.loader._FailedTest.test_worker_extension_providers` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 27: `unittest.loader._FailedTest.test_worker_extension_providers` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 28: `unittest.loader._FailedTest.test_worker_extension_providers` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 29: `unittest.loader._FailedTest.test_worker_extension_providers` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 30: `test_worker_fia26.FiaWorkerContractTests.test_finish_requires_off_before_close` — historical ordinary-entry admission contract.
  `RuntimeError: ORDINARY_TASK_ADAPTER_PENDING:26.fia_destination`
- errors 31: `test_worker_fia26.FiaWorkerContractTests.test_no_factory_cannot_prepare` — historical ordinary-entry admission contract.
  `RuntimeError: ORDINARY_TASK_ADAPTER_PENDING:26.fia_destination`
- errors 32: `test_worker_fia26.FiaWorkerContractTests.test_query_of_completed_legacy_request_never_collects` — historical ordinary-entry admission contract.
  `RuntimeError: ORDINARY_TASK_ADAPTER_PENDING:26.fia_destination`
- errors 33: `test_worker_fia26.FiaWorkerContractTests.test_query_reports_real_pending_to_common_quarantine` — historical ordinary-entry admission contract.
  `RuntimeError: ORDINARY_TASK_ADAPTER_PENDING:26.fia_destination`
- errors 34: `test_worker_quant.QuantWorkerTests.test_missing_deployment_cannot_prepare` — historical ordinary-entry admission contract.
  `RuntimeError: QUANT_ORDINARY_PROJECTION_BINDING_REQUIRED`
- errors 35: `test_worker_quant.QuantWorkerTests.test_query_satisfies_common_worker_actual_state_contract` — historical ordinary-entry admission contract.
  `RuntimeError: QUANT_ORDINARY_PROJECTION_BINDING_REQUIRED`
- errors 36: `worker_extension.test_attention28_stock_census.PublicStockCensusContracts.test_probe_protocol_finishes_observer_then_unregistered_same_worker_health` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'natural_attention_worker_core_probe'`
- errors 37: `worker_extension.test_gemm_lineage.GemmLineageTests.test_whole_request_observer_binds_both_actual_custom_gemm_modules` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 38: `worker_extension.test_kv41_task.KV41TaskTests.test_actual_completion_query_is_pure_and_two_owner_cycles` — pre-existing assertion/contract.
  `AttributeError: 'Fault41ServingProvider' object has no attribute 'rows'`
- errors 39: `worker_extension.test_kv41_task.KV41TaskTests.test_actual_completion_query_is_pure_and_two_owner_cycles` — pre-existing assertion/contract.
  `AttributeError: 'Fault41ServingProvider' object has no attribute 'health'`
- errors 40: `worker_extension.test_registration_extract.DeterministicImageTests.test_frozen_reviewer_exact_r5_bytes` — snapshot missing release/history artifact.
  `FileNotFoundError: [Errno 2] No such file or directory: '/work/releases/demoncatpfi-rc3-preview-20261122-r5/demoncatpfi-rc3-preview-20261122-r5.tar.gz'`
- errors 41: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 42: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 43: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 44: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 45: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 46: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 47: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 48: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 49: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 50: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 51: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
- errors 52: `unittest.loader._FailedTest.test_serving39_coverage` — environment/import or isolated-module dependency.
  `ModuleNotFoundError: No module named 'demoncat_fault39'`
