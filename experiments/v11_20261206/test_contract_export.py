import hashlib
import importlib
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from export_contract_survey import export, MODULES
from fault_injection.b3.recipes import RECIPES
from test_contract_observer import ModelWithLogits, Runner
from test_shared_contracts import groups

class ExportTests(unittest.TestCase):
    def test_standalone_readonly_kit_imports_and_probe_do_not_need_product_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root=pathlib.Path(folder)/'kit'
            result=export(root,RECIPES)
            manifest=json.loads((root/'manifest.json').read_bytes())
            self.assertEqual(result['manifest_sha256'],hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest())
            for name,digest in manifest.items():
                self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),digest)
            self.assertFalse((root/'dcatpfi_contract_survey/runtime.py').exists())
            sys.path.insert(0,str(root))
            try:
                survey=importlib.import_module('dcatpfi_contract_survey.contract_survey')
                worker=importlib.import_module('dcatpfi_contract_survey.worker')
                self.assertFalse(hasattr(worker.V11SurveyExtension,'dcat_v11_survey'))
                self.assertFalse(hasattr(worker.V11SurveyExtension,'demoncat_b3'))
                with patch('fault_injection.b3.runtime.Runtime.__init__',side_effect=AssertionError('product Runtime called')):
                    report=survey.inspect_worker(types.SimpleNamespace(model_runner=Runner(ModelWithLogits()),rank=0),
                                                 topology=groups(size=8),environment={'image':'CPU fixture'})
                self.assertEqual(report['deployment']['public_name_count'],65)
                self.assertFalse(report['injection_allowed'])
                self.assertNotIn('C20',report['deployment']['foundation']['blocking_contracts'])
            finally:
                sys.path.remove(str(root))
                for name in list(sys.modules):
                    if name.startswith('dcatpfi_contract_survey'):del sys.modules[name]

if __name__=='__main__':unittest.main()
