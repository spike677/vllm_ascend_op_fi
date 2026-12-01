import unittest
from tools.build_q38_candidate import selected


class CandidateSelection(unittest.TestCase):
    def test_all_three_distributions_and_new_tools_included(self):
        for path in ('pyproject.toml','src/pyproject.toml','fault39/pyproject.toml',
                     'dcatpfi_tools/registry.py','dcatpfi_tools/metadata.json',
                     'experiments/q38_a2_full_20261201/public_trace.py',
                     'experiments/blue_rows28_6_8_20261201/row6_product.py',
                     'experiments/blue_rows14_40_38_20261201/row38_native_product.py'):
            with self.subTest(path=path):self.assertTrue(selected(path))

    def test_raw_evidence_and_private_or_old_artifacts_excluded(self):
        for path in ('experiments/q38_a2_full_20261201/evidence/report.json',
                     'releases/old/source.py','intake/models/config.json','.env',
                     'fault_injection/__pycache__/state.py','models/weights.safetensors'):
            with self.subTest(path=path):self.assertFalse(selected(path))
