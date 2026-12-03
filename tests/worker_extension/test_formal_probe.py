import hashlib,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
import formal_probe
from tools.compile_formal_registry import runtime_identity
from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import RUNTIME_PACKAGES

class FormalProbe(unittest.TestCase):
    def test_live_boards_and_device_are_required(self):
        board=b'Software Version: 25.5\nFirmware Version: 7.8\nProduct Name: BOARD\n'
        response=NS(stdout=board,stderr=b'',check_returncode=lambda:None)
        with patch('fault_injection.environment._live_soc',return_value=(dict(logical_device=1),'INITIALIZED_TORCH_NPU_DEVICE_QUERY')),patch.object(formal_probe.subprocess,'run',return_value=response) as run:
            r=formal_probe.host_identity(NS(rank=1))
            self.assertEqual(r['driver'],'25.5');self.assertEqual(r['hardware_logical_device'],1)
            self.assertEqual(run.call_count,2);self.assertEqual(r['source'],'LIVE_TRUSTED_HOST_PROBE')
        with patch('fault_injection.environment._live_soc',return_value=(None,'BACKEND_NOT_INITIALIZED_NO_QUERY')):
            with self.assertRaisesRegex(ValueError,'LIVE_LOGICAL'):formal_probe.host_identity(NS(rank=0))

    def test_wheel_identity_includes_all_runtime_packages(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'one.whl'
            with zipfile.ZipFile(a,'w') as z:
                for name in RUNTIME_PACKAGES:z.writestr(name.replace('.','/')+'/__init__.py',b'# runtime\n')
            first=runtime_identity(d)
            with zipfile.ZipFile(a,'a') as z:z.writestr('dcatpfi_tools/metadata.json',b'{}')
            self.assertNotEqual(first,runtime_identity(d))
            with zipfile.ZipFile(Path(d)/'duplicate.whl','w') as z:z.writestr('dcatpfi_tools/__init__.py',b'# runtime\n')
            with self.assertRaisesRegex(ValueError,'DUPLICATE_INSTALLED'):runtime_identity(d)
