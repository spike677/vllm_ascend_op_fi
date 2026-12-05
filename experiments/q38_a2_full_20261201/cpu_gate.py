"""CPU-only checks in the pinned image; source identities accompany every run."""
import argparse, base64, io, json, subprocess, hashlib, tarfile, time
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
paths=[]
for folder in ['src','fault39/src','engineering_closure','fault_injection','tools','dcatpfi_tools','reference_host','tests/worker_extension','tests/product_tools','experiments/worker_core_v11_20261118','optional_effect/src','optional_effect/tests']:
    paths.extend(p for p in (REPO/folder).rglob('*.py') if '__pycache__' not in p.parts)

for folder in ['experiments/blue_rows14_40_38_20261201','experiments/blue_rows28_6_8_20261201','experiments/q38_a2_full_20261201']:
    paths.extend((REPO/folder).glob('*.py'));paths.extend((REPO/folder).glob('*.cpp'))
files={p.relative_to(REPO).as_posix():p.read_bytes() for p in paths}
files['dcatpfi_tools/metadata.json']=(REPO/'dcatpfi_tools/metadata.json').read_bytes()
files['tools/legacy-cfe-bin/demo.sh']=(REPO/'tools/legacy-cfe-bin/demo.sh').read_bytes()
files['releases/yellow-handoff/p5-b1/demo/typical-rows.json']=(REPO/'releases/yellow-handoff/p5-b1/demo/typical-rows.json').read_bytes()
files['releases/blue-q38-a2-v1-p5-b1-20261203/registration/formal-registry.json']=(REPO/'releases/blue-q38-a2-v1-p5-b1-20261203/registration/formal-registry.json').read_bytes()
files['experiments/q38_a2_full_20261201/execution-scope-migrated-20261202.json']=(HERE/'execution-scope-migrated-20261202.json').read_bytes()
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as tf:
    for name,raw in files.items():
        i=tarfile.TarInfo(name);i.size=len(raw);tf.addfile(i,io.BytesIO(raw))
modules=['test_external_generation_range','test_external_provider','test_external_control','test_external_sampling','test_external_vision','test_product_mode','test_product_automatic','test_product_control_refusal','test_product_rejection_recovery','test_product_host_safety','test_product_scope','test_row38_math','test_row38_site','test_kv_quant','test_kv_provider','test_kv_misdirect','test_native_quant','test_kv_byte_audit','test_kv_effect_evidence','test_quant_rows31_34','test_quant_rows_review','test_continuous_contract','test_core_discovery','test_product_registration','test_product_bootstrap','test_activation_quant_class','test_activation_quant_site','test_precision_transforms','test_contract','test_socket_integration','test_quant_wave_review','test_persistent_parameter_class','test_reverse_splitk_class','test_reverse_matmul_site','test_external_input_sites','test_module_input_pair','test_mlp_output_rows','test_reverse_head_site','test_external_persistent_regions','test_external_persistent_runtime','test_persistent_ingress','test_persistent_product_host','test_persistent_weight_example','test_parameter_provider','test_dynamic_quant_engine','test_batch_quant_site','test_product_batch','test_conv20_route','test_lm_head_provider','test_persistent_census_format','test_persistent_wave_review','test_q38_source_snapshot','test_weight_body_provider','test_physical_storage_witness','test_lm_head_wave_review','test_vocab_guard_admission','test_weight_body_wave_review']
modules+=['test_q38_public_jobs','test_q38_public_review','test_q38_public_trace','test_q38_public_http','test_product_effect_probe','test_q38_public_quant31']
modules+=['test_projection39_continuous','test_matmul_range_continuous']
modules+=['test_q38_projection_evidence','test_q38_integrated_rows','test_q38_candidate']
modules+=['test_row28_partition','test_row6_context','test_proxy_name']
modules+=['test_approved_quant','test_product_session_identity','test_nonfinite_effect','test_persistent_cli_capabilities','test_dcat_service_smoke','test_effect_raw']
modules+=['test_effect_raw_observer']
modules+=['test_target_census']
modules+=['test_effect_raw_report']
modules+=['test_act3_e0_review']
modules+=['test_effect_raw_adapter']
modules+=['test_effect_consistency']
modules+=['test_product_reopen','test_effect_visual']
modules+=['test_persistent_reopen']
modules+=['test_effect_persistent']
modules+=['test_effect_kv']
modules+=['test_shared_profile']
modules+=['test_effect_collection','test_mantissa3','test_recovery_request_rows','test_frozen_identity','test_service_baseline']
modules+=['test_effect_service_cache','test_batch_no_injection']
modules+=['test_frozen_snapshot']
modules+=['test_service_protocol']
modules+=['test_effect_hidden_rows']
modules+=['test_batch_service']
modules+=['test_qwen38_packaged','test_qwen38_migration_equivalence','test_lm_head_sampler','test_item_closing','test_segment_checkpoint']
modules+=['test_model_guard_trace','test_mechanism_identity']
modules+=['test_failure_boundary','test_final_equivalence','test_effect_offline_summary']
modules+=['test_forced_model_failure']
modules+=['test_forced_quarantine_ingress']
modules+=['test_release_chain']
modules+=['test_installed_wheel_probe']
modules+=['test_final_release_bundle']
modules+=['test_product_quarantine']
modules+=['test_profile_environment']
modules+=['test_final_run_plan']
modules+=['test_final_registration','test_alias_nondeterministic_review','test_formal_serial_queue','test_formal_registration','test_formal_probe','test_formal_job']
modules+=['test_merge_cfe','test_environment_admission','test_formal_unverified','test_unverified_frontend','test_legacy_entry','test_environment_review_capture']
modules+=['test_b1_transfer']
modules+=['test_b1_frontend']
modules+=['test_b1_http']
modules+=['test_b1_demo_shell']
modules+=['test_b1_review']
modules+=['test_b1_control_view']
modules+=['test_b1_measurement_archive']
modules+=['test_reference_host']
modules+=['test_service_index','test_deployment_extension','test_deployment_policy','test_report_display','test_image_join','test_host_cleanup',
          'test_b1_r2_legacy_duplicates','test_b1_r2_visual_template','test_installed_serving','test_indexed_dcat']
modules+=['test_batch_serving','test_r3_display']
modules+=['test_r4_display']
modules+=['test_recovery_policy','test_measured_lifecycle','test_qwen38_tp_candidate','test_availability_projection']
modules+=['test_persistent_step_guard']
modules+=['test_persistent_step_recovery','test_request_kv_regions','test_persistent_kv_example']
modules+=['test_persistent_worker_boundary']
modules+=['test_scheduler_control','test_persistent_measured_lifecycle']
modules+=['test_product_business_frames']
modules+=['test_measured_registration']
modules+=['test_unavailable_session']
modules+=['test_capability_cache','test_formal_phase_equivalence']
parser=argparse.ArgumentParser();parser.add_argument('--modules',nargs='+',choices=modules);selected=parser.parse_args().modules
if selected:modules=selected
code='''import base64,pathlib,sys,unittest,tarfile,io,json
root=pathlib.Path('/tmp/rows-cpu');root.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)),mode='r:gz') as tf:tf.extractall(root)
for name in ['', 'src','reference_host','optional_effect/src','optional_effect/tests','tests/worker_extension','tests/product_tools','experiments/worker_core_v11_20261118','experiments/blue_rows14_40_38_20261201','experiments/blue_rows28_6_8_20261201','experiments/q38_a2_full_20261201']:sys.path.insert(0,str(root/name))
import row38_product,kv_rows_product,wave_quant,external_persistent_census,parameter_provider,external_persistent_product_probe
r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(MODULES))
print('CPU_RESULT='+json.dumps(dict(tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),skipped=len(r.skipped))))
raise SystemExit(not r.wasSuccessful())
'''.replace('PAYLOAD',repr(base64.b64encode(buf.getvalue()).decode())).replace('MODULES',repr(modules))
args=['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-']
remote='import base64,subprocess\nraise SystemExit(subprocess.run('+repr(args)+',input=base64.b64decode('+repr(base64.b64encode(code.encode()).decode())+')).returncode)'
v=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
(HERE/('cpu-'+str(time.time_ns())+'.json')).write_text(json.dumps(dict(exit_code=v.returncode,modules=modules,output=v.stdout+v.stderr,files={p:hashlib.sha256(b).hexdigest() for p,b in files.items()}),indent=2)+'\n',encoding='utf-8',newline='\n')
print((v.stdout+v.stderr)[-2200:]);raise SystemExit(v.returncode)
