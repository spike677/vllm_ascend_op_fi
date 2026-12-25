"""Product source selection. Build modules are copied unchanged by setuptools."""
from setuptools import find_namespace_packages, find_packages, setup
from pathlib import Path
from setuptools.command.build_py import build_py

WITNESS = 'demoncat.runtime.vllm_ascend.worker_extension.qwen38'
HOST = frozenset("""
    __init__ b3_cli b3_control b3_display b3_host_entry b3_public_names b3_registry
    consistency_gate deployment_metadata effect_consistency effect_modalities
    effect_recovery equivalence frozen_identity hidden_rows measured_registration
    position_adapter position_diagnostics position_groups position_matcher position_view
    records release_chain service_baseline service_api service_control service_engine service_encoder
    effect_client effect_worker effect_distribution effect_channels effect_sampling effect_target effect_transfer effect_han_data effect_nan
    service_transition_evidence service_entry service_install service_native service_socket service_discovery service_discovery_report service_replicas service_v41_replay service_ep_observer service_ep_scale_preflight service_ep_code_preflight service_ep_scale service_ep_gather_step service_ep_gather_return service_ep_column_call service_ep_commit service_ep_resident service_resident_recheck service_ep_stack_call service_ep_wire service_ep_route service_ep_route_call service_ep_frames service_ep_temporary service_ep_reference service_ep_inputs service_tp_observer service_tp_measurement
    service_projection_measurement service_routed_measurement
    service_replica_checks service_replica_cache service_replica_switch service_replica_target
    service_combined service_dedicated service_dedicated_worker service_paired_commands service_dedicated_gate service_dedicated_single service_reload_control service_reload_probe
""".split())


class ProductSources(build_py):
    def run(self):
        super().run()
        for filename, failure in (('projection_targets.json', 'MISSING_OR_MODIFIED_PROJECTION_PLAN'),
                                  ('layer_roles.json', 'MISSING_OR_MODIFIED_LAYER_ROLES')):
            resource = Path('fault_injection/b3') / filename
            staged = Path(self.build_lib) / resource
            if not self.dry_run and (not staged.is_file() or staged.read_bytes() != resource.read_bytes()):
                raise RuntimeError(failure)
        # The Effects worker also loads helpers lazily (e.g. KV and NaN).
        # Check the whole source family, including subpackages, against staging.
        if not self.dry_run:
            host = Path('dcatpfi_tools')
            for source in (*host.glob('effect_*.py'), *(host / 'effects').rglob('*.py')):
                staged = Path(self.build_lib) / source
                if not staged.is_file() or staged.read_bytes() != source.read_bytes():
                    raise RuntimeError('MISSING_OR_MODIFIED_EFFECT_MODULE: ' + str(source))
        # Both endpoints are required even when no V2 model is loaded during a build.
        for endpoint in ('fault_injection/b3/service_v41_v2_rows.py',
                         'dcatpfi_tools/service_v41_replay.py'):
            target = Path(self.build_lib) / endpoint
            if not self.dry_run and (not target.is_file() or target.read_bytes() != Path(endpoint).read_bytes()):
                raise RuntimeError('MISSING_OR_MODIFIED_REPLAY_ENDPOINT: ' + endpoint)

    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        # The optional strategy bridge needs a separate Native distribution.
        if package == 'fault_injection':
            modules = [m for m in modules if m[1] != 'strategy']
        allow = {'dcatpfi_tools': HOST, WITNESS: {'__init__', 'physical_storage_witness', 'lm_head_sources'}}.get(package)
        return [m for m in modules if allow is None or m[1] in allow]


setup(cmdclass={'build_py': ProductSources}, include_package_data=False,
      packages=[WITNESS] + find_packages(
          include=['dcatpfi_tools', 'dcatpfi_tools.effects', 'dcatpfi_tools.effects.*']
      ) + find_namespace_packages(
          include=['fault_injection', 'fault_injection.*'],
          exclude=['*.tests', '*.tests.*', '*.__pycache__',
                   'fault_injection.native_build', 'fault_injection.native_build.*',
                   'fault_injection.native_adapters.attention28',
                   'fault_injection.native_adapters.attention28.*']),
      package_dir={WITNESS: 'src/' + WITNESS.replace('.', '/')})
