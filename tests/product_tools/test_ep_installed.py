"""The host validator must use the installed modules of the measured wheel."""
from unittest import TestCase
from ep_installed import verify_sources


class InstalledReplay(TestCase):
    def setUp(self):
        self.files = {p:str(i)*64 for i,p in enumerate([
            'dcatpfi_tools/service_ep_observer.py',
            'fault_injection/b3/service_dispatch_ops.py',
            'fault_injection/b3/service_worker.py',
            'dcatpfi_tools/service_replicas.py'])}
        self.before = dict(sha256='a'*64, version='1')
        self.installed = dict(**self.before, loaded=self.files.copy())

    def test_equal(self):
        self.assertEqual(verify_sources(self.files,self.installed,self.before), self.files)

    def test_other_site(self):
        with self.assertRaisesRegex(ValueError,'EP_INSTALL_SCOPE'):
            verify_sources(self.files,self.installed,dict(self.before,sha256='b'*64))

    def test_not_loaded(self):
        self.installed['loaded'].pop('dcatpfi_tools/service_ep_observer.py')
        with self.assertRaisesRegex(ValueError,'EP_LOADED_PRODUCT'):
            verify_sources(self.files,self.installed,self.before)

    def test_other_function(self):
        self.installed['loaded']['fault_injection/b3/service_dispatch_ops.py']='e'*64
        with self.assertRaisesRegex(ValueError,'EP_LOADED_PRODUCT'):
            verify_sources(self.files,self.installed,self.before)
