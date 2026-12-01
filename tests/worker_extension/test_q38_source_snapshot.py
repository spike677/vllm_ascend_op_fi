import tempfile,unittest
from pathlib import Path
from experiments.q38_a2_full_20261201.source_snapshot import source_files

class SourceSnapshotTests(unittest.TestCase):
    def test_receipts_excluded_headers_and_required_metadata_included(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ('dcatpfi_tools/metadata.json','experiments/q38_a2_full_20261201/cpu-123.json','experiments/q38_a2_full_20261201/evidence/a.py','fault_injection/n.h','fault_injection/run.sh','src/registered.json'):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
            a=source_files(root)
            self.assertEqual(set(a),{'dcatpfi_tools/metadata.json','fault_injection/n.h','fault_injection/run.sh','src/registered.json'})
            (root/'experiments/q38_a2_full_20261201/cpu-123.json').write_text('{"new":true}')
            self.assertEqual(a,source_files(root))
    def test_missing_metadata_is_not_silently_omitted(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'REQUIRED_RUNTIME_DATA_MISSING'):source_files(d)
