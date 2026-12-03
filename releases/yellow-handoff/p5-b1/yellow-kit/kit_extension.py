"""Dedicated offline deployment extension; never changes packaged runtime."""
import hashlib, json, os, subprocess
from pathlib import Path
from shared_profile_control import SharedProfileExtension
from dcatpfi_effect.worker import EffectWorkerExtension


def live_host(worker):
    from fault_injection.environment import _live_soc
    soc, source = _live_soc()
    cards = json.loads(os.environ['KIT_PHYSICAL_CARDS'])
    if source != 'INITIALIZED_TORCH_NPU_DEVICE_QUERY' or soc['logical_device'] not in range(len(cards)):
        raise ValueError('KIT_LIVE_LOGICAL_DEVICE_REQUIRED')
    boards, hashes = {}, {}
    for card in cards:
        p = subprocess.run(['/usr/local/bin/npu-smi', 'info', '-t', 'board', '-i', str(card)], capture_output=True, timeout=20, check=True)
        fields = {s.split(':', 1)[0].strip(): s.split(':', 1)[1].strip() for s in p.stdout.decode().splitlines() if ':' in s}
        boards[str(card)] = {k: fields[k] for k in ('Software Version', 'Firmware Version', 'Product Name')}
        hashes[str(card)] = hashlib.sha256(p.stdout + p.stderr).hexdigest()
    if any(b != next(iter(boards.values())) for b in boards.values()):
        raise ValueError('KIT_BOARD_IDENTITY_SPLIT')
    b = next(iter(boards.values()))
    return dict(source='LIVE_TRUSTED_HOST_PROBE', rank=worker.rank, hardware_logical_device=soc['logical_device'],
                driver=b['Software Version'], firmware=b['Firmware Version'], observed_boards=boards, raw_sha256=hashes)


class KitExtension(EffectWorkerExtension, SharedProfileExtension):
    def installed_wheel_origins(self):
        try:
            from kit_installed_probe import observe
            return observe(self.rank)
        except Exception as error:
            return dict(rank=self.rank,status='REFUSED',error_type=type(error).__name__,reason=str(error))

    def kit_control(self, action, options):
        # Public control failures remain structured; no Worker exception escapes.
        try:
            if os.environ.get('KIT_TRUSTED_DEDICATED') != '1':
                raise PermissionError('KIT_DEDICATED_BOOTSTRAP_REQUIRED')
            from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for, configure_deployment_acceptance
            from demoncat.runtime.vllm_ascend.worker_extension.qwen38.bootstrap import bind, idle
            from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import install, environment_assessment
            if action == 'initialize' and options == {}:
                if authority_for(self) is not None:
                    raise ValueError('KIT_INITIALIZE_ONCE')
                source = os.environ['KIT_AUTHORITY_SOURCE']
                if source not in ('BLUE_COMBINATION', 'YELLOW_DEDICATED_INSTANCE'):
                    raise ValueError('KIT_AUTHORITY_SOURCE_INVALID')
                # Explicitly load the same-image, byte-verified read-only binds.
                # This does not arm a Native provider. Runtime gates inspect
                # the real ELF mappings, inode and CANN metadata afterward.
                import ctypes
                self._kit_runtime_handles=[ctypes.CDLL(n) for n in ('libascendcl.so','libruntime.so')]
                auth = configure_deployment_acceptance(self, source=source,
                    authorize_operator=lambda p,a:p in ('product-acceptance', 'v2-example'))
                bind(self, authority=auth, product_operator='product-acceptance', persistent_operator='v2-example')
                proof = install(self, authority=auth, operator='product-acceptance',
                    path='/release/registration/formal-registry.json', expected_sha256=os.environ['KIT_REGISTRY_SHA'], observe_host=live_host,
                    native_paths={k:'/source/native/'+v for k,v in dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items()})
                return dict(rank=self.rank, status='INITIALIZED', registration=proof)
            idle(self)
            if action == 'assess' and options == {}:
                doc = json.loads(Path('/release/registration/formal-registry.json').read_bytes())
                from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import identity
                actual,_=identity(self,live_host)
                return dict(rank=self.rank, status='ASSESSED', items={r['l3']['mechanism']:environment_assessment(self,r['l3']['mechanism'],actual=actual) for r in doc['records']})
            if action == 'configure':
                return super().suite_control('configure', options)
            raise ValueError('KIT_CONTROL_UNKNOWN')
        except Exception as e:
            return dict(rank=self.rank, status='REFUSED', error_type=type(e).__name__, reason=str(e))
