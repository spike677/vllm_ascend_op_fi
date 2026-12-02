import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments/q38_a2_full_20261201'))
from portable_effect_refs import export, verify


class PortableEvidence(unittest.TestCase):
    def fixture(self, root, marker):
        root.mkdir()
        files = {}
        def save(name, value):
            raw = (json.dumps(value, indent=3) + '\n').encode()
            local = 'r' + str(len(files)) + '.json'
            (root / local).write_bytes(raw)
            files[name] = dict(local=local, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            return dict(path='/evidence/' + name, sha256=files[name]['sha256'])
        baseline = save('service-baseline.json', dict(logits_sha256=marker, counts=[1, 2]))
        scalar = save('EFFECT-RAW-x.json', dict(service_baseline=baseline, eligible=32, owner='owner-a'))
        save('effect_x.json', dict(scopes=[dict(effect_raw=scalar)], service_baseline=baseline))
        (root / 'sources.json').write_text(json.dumps(dict(remote='/evidence', files=files)))
        return files

    def test_two_services_same_filename_do_not_alias_or_change_measurements(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); output = root / 'archive'
            a = self.fixture(root / 'a', 'a' * 64); b = self.fixture(root / 'b', 'b' * 64)
            results = [export(root / n, output, 'effect_x.json') for n in ('a', 'b')]
            self.assertNotEqual(results[0]['effect_view'], results[1]['effect_view'])
            for result, source, original in zip(results, ('a', 'b'), (a, b)):
                self.assertEqual(verify(output, result['transport'])['status'], 'PASSED')
                for item in result['records']:
                    self.assertEqual((output / item['original']['path']).read_bytes(),
                                     (root / source / original[item['source_name']]['local']).read_bytes())

    def test_original_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); files = self.fixture(root / 'a', 'a')
            (root / 'a' / files['EFFECT-RAW-x.json']['local']).write_text('{}')
            with self.assertRaisesRegex(ValueError, 'ORIGINAL_TRANSFER_SHA_MISMATCH'):
                export(root / 'a', root / 'archive', 'effect_x.json')

    def test_rehashed_numeric_change_in_view_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.fixture(root / 'a', 'a'); output = root / 'archive'
            result = export(root / 'a', output, 'effect_x.json')
            receipt = json.loads((output / result['transport']['path']).read_bytes())
            row = next(r for r in receipt['records'] if r['source_name'] == 'EFFECT-RAW-x.json')
            path = output / row['view']['path']; value = json.loads(path.read_bytes()); value['eligible'] = 0
            raw = json.dumps(value).encode(); path.write_bytes(raw)
            row['view']['sha256'] = hashlib.sha256(raw).hexdigest()
            # Updating the transport receipt cannot turn a value change into a relocation.
            raw = json.dumps(receipt).encode(); p = output / result['transport']['path']; p.write_bytes(raw)
            ref = dict(result['transport'], sha256=hashlib.sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, 'TRANSPORT_CHANGED_NONREFERENCE_DATA'):
                verify(output, ref)


if __name__ == '__main__':
    unittest.main()
