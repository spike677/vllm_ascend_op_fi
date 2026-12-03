import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from verify_p5b_delivery import inside, restore, verify
from tools.bind_acceptance_frontend import records_from_capabilities


class DeliveryTests(unittest.TestCase):
    def test_manifest_refuses_pending_and_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'manifest.json').write_text(json.dumps(dict(status='PENDING')))
            with self.assertRaisesRegex(ValueError, 'FINAL_MANIFEST'):
                verify(root)
            for name in ('../escape', 'originals/../../escape', 'a\\b'):
                with self.assertRaises(ValueError):
                    inside(root, name)

    def test_archive_verifies_digest_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); raw = b'original'; digest = hashlib.sha256(raw).hexdigest()
            archive = root / 'originals.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('originals/' + digest, raw)
            expected = dict(bytes=archive.stat().st_size, sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), objects=1)
            self.assertEqual(restore(root, archive, expected, write=True), 1)
            target = root / 'registration/originals' / digest
            target.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'EXISTING_ORIGINAL'):
                restore(root, archive, expected, write=True)
            self.assertEqual(target.read_bytes(), b'changed')

    def test_live_acceptance_view_never_borrows_formal_authority(self):
        info = dict(mode='PRODUCT_ACCEPTANCE_ONLY', deployment_sha256='a' * 64,
            candidates=[dict(mechanism='18.api_half', mode='PRODUCT_ACCEPTANCE_ONLY',
                registration_sha256='a' * 64, product_qualified=False, range=dict(max_tokens=4))])
        meta = [dict(mechanism='18.api_half', class_id='A.precision')]
        row = records_from_capabilities(info, meta)[0]
        self.assertFalse(row['qualification_granted'])
        self.assertNotIn('admission_record_sha256', row)
        info['candidates'][0]['admission_record_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'CAPABILITY_INVALID'):
            records_from_capabilities(info, meta)
        info['mode'] = 'PRODUCT_REGISTERED'
        with self.assertRaisesRegex(ValueError, 'LIVE_ACCEPTANCE'):
            records_from_capabilities(info, meta)


if __name__ == '__main__':
    unittest.main()
