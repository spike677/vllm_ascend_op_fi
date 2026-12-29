"""Separate the wheel, reviewed acceptance client and current working copy."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.service_release import build_paired_accept as build
from tools.service_release import paired_provenance as provenance
from tools.service_release.inventory import sha


class SourceReproduction(unittest.TestCase):
    def receipt(self,entry=b'from .helper import one\n'):
        sources={'tools/service_validation/paired_accept.py':entry,
                 'tools/service_validation/helper.py':b'one = 1\n'}
        for name,data in sources.items():
            (self.tmp/Path(name).name).write_bytes(data)
        frozen=build.build(self.tmp,self.tmp/'old.pyz')
        key='tools/service_release/build_paired_accept.py'
        sources[key]=Path(build.__file__).read_bytes()
        self.files=sources
        return dict(client=frozen,tools={key:sha(sources[key])})

    def setUp(self):
        work=TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tmp=Path(work.name)

    def repeat(self,receipt):
        with patch.object(provenance,'_file',side_effect=lambda r,c,n:self.files[n]):
            return provenance.reproduce(self.tmp,'test-commit',receipt)

    def test_rebuilt_archive_includes_transitive_helper(self):
        receipt=self.receipt()
        result=self.repeat(receipt)
        self.assertEqual(result['sha256'],receipt['client']['sha256'])
        self.assertFalse(result['product_included'])
        self.assertEqual(result['files'],5)
        self.files['tools/service_validation/helper.py']+=b'# different\n'
        with self.assertRaisesRegex(ValueError,'CLIENT_SOURCE'):
            self.repeat(receipt)

    def test_wrong_archive_and_path(self):
        receipt=self.receipt()
        receipt['client']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'CLIENT_CONTENT'):
            self.repeat(receipt)
        receipt['client']['sources']['../invalid.py']='0'*64
        with self.assertRaisesRegex(ValueError,'CLIENT_PATH'):
            self.repeat(receipt)

    def test_dynamic_dependency_not_counted_as_static_closure(self):
        receipt=self.receipt(b'from importlib import import_module as imp\nimp("tools.untrusted_lab.other")\n')
        with self.assertRaisesRegex(ValueError,'CLIENT_IMPORT'):
            self.repeat(receipt)

    def test_foreign_tool_version(self):
        receipt=self.receipt()
        receipt['tools']['tools/service_release/build_paired_accept.py']='0'*64
        with self.assertRaisesRegex(ValueError,'CLIENT_BUILDER'):
            self.repeat(receipt)

    def diff(self,first,second=()):
        manifest=b'path\tsource_sha256\tdisposition\ntools/service_validation/helper.py\t0\tvalidation\n'
        build_info=dict(commit='v0',dependencies=dict(inventory=1))
        client=dict(client=dict(sources={'tools/service_validation/helper.py':sha(b'old')}))
        with patch.object(provenance,'changed_sources',side_effect=[first,second]), \
             patch.object(provenance.inventory,'git',return_value=b'100644 blob oid\tf\x00'), \
             patch.object(provenance,'_file',return_value=b'current'):
            return provenance.compare(self.tmp,build_info,manifest,'v2',client,'v1')

    def test_client_edit_reverted_between_builds(self):
        key='tools/service_validation/helper.py'
        change,=self.diff([], [key])
        self.assertEqual(change['path'],key)
        self.assertTrue(change['included_in_client'])
        self.assertNotEqual(change['sealed_client_sha256'],change['after'])

    def test_product_drift_requires_new_build(self):
        for key in ['setup.py','dcatpfi_tools/service_dedicated.py',
                    'fault_injection/b3/projection_targets.json']:
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'REBUILD'):
                self.diff([key])
