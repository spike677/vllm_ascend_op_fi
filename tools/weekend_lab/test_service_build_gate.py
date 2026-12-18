"""Create minimal wheel records to exercise build refusal without loading a framework."""
import io
import unittest
from zipfile import ZipFile
from service_build_gate import DENY, verify


class BuildGateTests(unittest.TestCase):
    def setUp(self):
        self.table=('path\tdecision\tdev_reachable\n'
                    f'admin_only/replay.py\t{DENY}\t-\n'
                    'external/helper.py\tlegacy\tY\n').encode()
        self.entry='demo.dist-info/entry_points.txt'
        self.files={
            self.entry:('[console_scripts]\n'
                        'dcat = dcatpfi_tools.service_entry:dcat\n'
                        'dcatpfi-registry = dcatpfi_tools.service_entry:registry\n'
                        'dcatpfi-service = dcatpfi_tools.service_entry:host\n'
                        '[vllm.general_plugins]\ndcatpfi_service = dcatpfi_tools.service_native:register\n'),
            'dcatpfi_tools/service_entry.py':'def dcat(): pass\ndef registry(): pass\ndef host(): pass\n',
            'dcatpfi_tools/service_native.py':'def register(): pass\nclass Middleware: pass\n',
            'fault_injection/b3/service_worker.py':'class ServiceExtension: pass\n',
            'dcatpfi_tools/service_socket.py':'class LocalControl: pass\n',
            'dcatpfi_tools/service_discovery.py':'class Discovery: pass\nclass ReadOnlyWorker: pass\n',
            'dcatpfi_tools/service_ep_observer.py':'class ObserverWorker: pass\n',
            'dcatpfi_tools/service_tp_observer.py':'class ObserverWorker: pass\n',
            'dcatpfi_tools/service_replica_checks.py':'class NativeReceipts: pass\n',
            'dcatpfi_tools/service_replica_switch.py':'class DedicatedSwitch: pass\n',
            'dcatpfi_tools/service_dedicated.py':'class PairedControl: pass\n',
            'dcatpfi_tools/service_dedicated_single.py':'class SingleDiscovery: pass\n',
            'dcatpfi_tools/service_dedicated_gate.py':'class Middleware: pass\n',
            'dcatpfi_tools/service_dedicated_worker.py':'class DedicatedWorker: pass\n',
        }

    def run_check(self):
        with ZipFile(io.BytesIO(),'w') as z:
            for p,raw in self.files.items():
                z.writestr(p,raw)
            return verify(z,inventory=self.table)

    def test_missing_read_only_class(self):
        self.files['dcatpfi_tools/service_discovery.py']='class Discovery: pass\n'
        with self.assertRaisesRegex(ValueError, 'MISSING_ENTRY:.*:ReadOnlyWorker'):
            self.run_check()

    def test_missing_tp_observer(self):
        del self.files['dcatpfi_tools/service_tp_observer.py']
        with self.assertRaisesRegex(ValueError, 'MISSING_ENTRY:.*service_tp_observer:ObserverWorker'):
            self.run_check()

    def test_missing_replica_switch(self):
        del self.files['dcatpfi_tools/service_replica_switch.py']
        with self.assertRaisesRegex(ValueError, 'MISSING_ENTRY:.*:DedicatedSwitch'):
            self.run_check()

    def test_current_deny_policy(self):
        self.assertEqual(self.run_check()['denied'],1)
        self.files['dcatpfi_tools/private.py']='from admin_only import replay'
        with self.assertRaisesRegex(ValueError,'DEVELOPMENT_IMPORT'):
            self.run_check()
        self.table=self.table.replace(b'admin_only/replay',b'admin_only/next')
        self.assertEqual(self.run_check()['denied'],1)

    def test_static_indirect_and_dynamic(self):
        self.files['dcatpfi_tools/service_entry.py']+='from . import helper\n'
        for code in ('from experiments import sample', 'import tools.weekend_lab.x',
                     'import external.helper', 'from weekend_lab import one',
                     'from importlib import import_module as load\nload("too"+"ls.bad")',
                     'import importlib\nfor p in ("one","admin_only.replay"): importlib.import_module(p)',
                     '__import__("reference_host")', '__import__(runtime_name)'):
            with self.subTest(code=code):
                self.files['dcatpfi_tools/helper.py']=code
                with self.assertRaisesRegex(ValueError,'DEVELOPMENT_IMPORT|UNRESOLVED_DYNAMIC_IMPORT'):
                    self.run_check()

    def test_missing_lazy_runtime_module(self):
        for statement,member in [
            ('from .service_encoder import encoder_fence','dcatpfi_tools/service_encoder.py'),
            ('from . import service_encoder','dcatpfi_tools/service_encoder.py'),
            ('from fault_injection.b3.service_visual import Visual','fault_injection/b3/service_visual.py'),
            ('import importlib; importlib.import_module("dcatpfi_tools.service_encoder")',
             'dcatpfi_tools/service_encoder.py'),
        ]:
            with self.subTest(statement=statement):
                self.files['dcatpfi_tools/service_control.py']='def switch():\n    '+statement
                with self.assertRaisesRegex(ValueError,'MISSING_SERVICE_MODULE'):
                    self.run_check()
                self.files[member]='class Visual: pass\ndef encoder_fence(): pass'
                self.run_check()
                del self.files[member]

    def test_uninstalled_plugin_or_worker(self):
        for member in list(self.files):
            raw=self.files.pop(member)
            with self.assertRaisesRegex(ValueError,'ENTRY'):
                self.run_check()
            self.files[member]=raw
        self.files['dcatpfi_tools/service_native.py']='class Middleware: pass'
        with self.assertRaisesRegex(ValueError,'MISSING_ENTRY'):
            self.run_check()

    def test_unregistered_plugin(self):
        self.files[self.entry]=self.files[self.entry].split('[vllm.general_plugins]')[0]
        with self.assertRaisesRegex(ValueError,'ENTRY_DRIFT'):
            self.run_check()
