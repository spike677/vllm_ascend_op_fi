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

class ReplayCLI(TestCase):
    def test_reproduced_failure_never_becomes_success(self):
        import io
        from unittest.mock import patch
        from ep_installed import main
        for ok in (False,True):
            with patch('ep_installed.verify_replay',return_value=dict(strict_passed=ok)), \
                    patch('pathlib.Path.read_bytes',return_value=b'{}'), \
                    patch('sys.stdout',new_callable=io.StringIO):
                self.assertEqual(main(['place','expected','scope']),0 if ok else 4)

    def test_scope_drift_before_reading_archive(self):
        from unittest.mock import Mock
        from ep_installed import verify_replay
        scope = Mock()
        scope.read_bytes.return_value = b'{}'
        with self.assertRaisesRegex(ValueError,'EP_SCOPE_HASH'):
            verify_replay(None,{'baseline':'a'*64},scope)
