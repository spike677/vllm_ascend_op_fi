"""An uninitialized GDN launcher is not a missing model component."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import mock_open, patch

from fault_injection.b3 import service_gdn as gdn


class GDNLibrary(TestCase):
    def test_lazy_load_is_distinct_from_path_and_binary_errors(self):
        for module in (SimpleNamespace(), SimpleNamespace(_loaded_path=None)):
            with self.assertRaisesRegex(ValueError, '^ALIAS_LAUNCHER_NOT_LOADED$'):
                gdn.library(module)
        for path in ('', 'libfla_npu_stable.so', False):
            with self.assertRaisesRegex(ValueError, '^ALIAS_LAUNCHER_PATH$'):
                gdn.library(SimpleNamespace(_loaded_path=path))

    def test_exact_mapping(self):
        with TemporaryDirectory() as folder:
            p = (Path(folder)/'libfla_npu_stable.so').resolve()
            p.write_bytes(b'fixture')
            mod = SimpleNamespace(_loaded_path=str(p))
            with patch('builtins.open',mock_open(read_data='')):
                with self.assertRaisesRegex(ValueError,'ALIAS_NOT_MAPPED'):
                    gdn.library(mod)
            digest = sha256(p.read_bytes()).hexdigest()
            node = p.stat().st_ino
            with patch.object(gdn, 'LAUNCHER', digest):
                for name, inode, flags in [(str(p)+'x',node,'r-xp'),(p,node+1,'r-xp'),(p,node,'r--p'),(p,node,'rwxp')]:
                    row = f'0000-1000 {flags} 0 00:00 {inode} {name}\n'
                    with patch('builtins.open', mock_open(read_data=row)):
                        with self.assertRaisesRegex(ValueError, 'ALIAS_NOT_MAPPED'):
                            gdn.library(mod)
                row = f'0000-1000 r-xp 0 00:00 {node} {p}\n'
                with patch('builtins.open', mock_open(read_data=row)):
                    self.assertEqual(gdn.library(mod),dict(path=str(p),sha256=digest,unverified=False))
            with patch('builtins.open',mock_open(read_data=row)):
                self.assertEqual(gdn.library(mod),dict(path=str(p),sha256=digest,unverified=True))
