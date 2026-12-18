import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.service_release.image_check import installed_readers
from tools.service_release.review_images import check_archive, parse, reconcile_readers
from tools.service_release.install_check import digest
from tools.service_release.check_upgrades import field_upgrade


class ImageContracts(unittest.TestCase):
    def test_model_specific_versions(self):
        q = installed_readers('q4')
        v = installed_readers('v41')
        self.assertEqual(set(q),set(v))
        self.assertEqual(q['kv.misdirect.in_block']['version'], '3.0.0')
        self.assertEqual(v['kv.misdirect.in_block']['version'], '3.1.0')
        self.assertEqual(v['kv.misdirect.previous_seed']['version'], '2.1.0')
        self.assertEqual(v['projection.nonfinite']['version'], '3.2.0')
        self.assertEqual(v['sampling.noise_bias']['version'], '3.1.0')
        self.assertRaisesRegex(ValueError,'PROFILE',installed_readers,'unknown')
        self.assertEqual(reconcile_readers(v,v),{})
        old = copy.deepcopy(v)
        for entry in old.values():
            entry['version'] = entry.pop('base_version')
        corrections = reconcile_readers(old,v)
        self.assertEqual(set(corrections),{k for k in v if v[k]['base_version']!=v[k]['version']})
        for field in ('version','expected_reader','internal','role'):
            with self.subTest(field=field):
                wrong = copy.deepcopy(old)
                wrong['kv.misdirect.in_block'][field] = 'unexpected'
                self.assertRaisesRegex(ValueError,'UNEXPLAINED',reconcile_readers,wrong,v)
        self.assertRaisesRegex(ValueError,'NAMES',reconcile_readers,{},v)

    def test_wrong_default_not_overwritten(self):
        v = installed_readers('v41')
        wrong = copy.deepcopy(v)
        wrong['kv.tail_corruption']['version'] = wrong['kv.tail_corruption']['base_version']
        self.assertRaisesRegex(ValueError,'RESOLVED_ROLE',reconcile_readers,wrong,v)

    def test_replayed_or_missing_marker(self):
        for raw in (b'',b'OK {}\nOK {}\n'):
            self.assertRaisesRegex(ValueError,'LOG_MARKER',parse,b'OK ',raw)
        self.assertEqual(parse(b'OK ',b'trace OK {}\nOK {"only":true}\n'),{'only':True})

    def test_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'m.py').write_bytes(b'1')
            raw = (digest(b'1')+'  m.py\n').encode()
            (p/'SHA256SUMS').write_bytes(raw)
            self.assertEqual(check_archive(p,digest(raw)),{'m.py':digest(b'1')})
            self.assertRaisesRegex(ValueError,'SEAL',check_archive,p,'0'*64)
            (p/'extra.py').write_bytes(b'x')
            self.assertRaisesRegex(ValueError,'EXTRA_INPUT',check_archive,p,digest(raw))
            (p/'m.py').write_bytes(b'2')
            self.assertRaisesRegex(ValueError,'INPUT_DRIFT',check_archive,p,digest(raw))

    def test_kit_identity_precedes_venv(self):
        with tempfile.TemporaryDirectory() as tmp, patch('tools.service_release.check_upgrades.exercise') as call:
            archive = Path(tmp)/'old.zip'
            archive.write_bytes(b'not the signed kit')
            self.assertRaisesRegex(ValueError,'KIT_IDENTITY',field_upgrade,None,
                                   dict(name='old.zip',sha256='0'*64),archive)
            call.assert_not_called()
