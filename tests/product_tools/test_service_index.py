"""Real CPU-only Unix routing; no product provider is enabled by an index."""
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch
from dcatpfi_tools import service_index as index
from dcatpfi_tools.records import Refusal


@unittest.skipUnless(os.name=='posix','Linux process generations and Unix permissions')
class ServiceIndex(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='dcat-index-');self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.path=self.root/'current'/'index.json'
        self.registry=self.root/'l3.json';self.registry.write_text('{}');self.registry.chmod(0o600)
        self.socket=socket.socket(socket.AF_UNIX);self.addCleanup(self.socket.close)
        self.socket_path=self.root/'product.sock';self.socket.bind(str(self.socket_path));self.socket_path.chmod(0o600)
        self.name='18.api_half'
    def publish(self):
        return index.publish({self.name:self.socket_path},self.registry,path=self.path,
                             endpoints={'effect':self.socket_path})
    def modify(self,change):
        value=json.loads(self.path.read_bytes());change(value);self.path.write_text(json.dumps(value))
    def test_roundtrip_without_environment_and_owner_checked_shutdown(self):
        with patch.dict(os.environ,{},clear=True):
            service=self.publish();route=index.resolve(self.name,path=self.path)
            self.assertEqual(route['socket'],str(self.socket_path))
            self.assertEqual(index.resolve(self.name,path=self.path,endpoint='effect')['socket'],str(self.socket_path))
            with self.assertRaisesRegex(Refusal,'OWNER_MISMATCH'):index.unpublish('other',path=self.path)
            self.assertTrue(self.path.exists());index.unpublish(service,path=self.path)
            self.assertFalse(self.path.exists());self.assertTrue(self.socket_path.exists())
    def test_multiple_services_never_choose_first(self):
        self.publish()
        with self.assertRaisesRegex(Refusal,'MULTIPLE_ACTIVE'):self.publish()
        self.modify(lambda v:v['services'].append(v['services'][0]))
        with self.assertRaisesRegex(Refusal,'MULTIPLE_ACTIVE'):index.resolve(path=self.path)
    def test_process_generation_and_socket_identity(self):
        self.publish();self.modify(lambda v:v['services'][0]['process'].update(start_ticks='-1'))
        with self.assertRaisesRegex(Refusal,'STALE_PROCESS'):index.resolve(path=self.path)
        self.modify(lambda v:v['services'][0].update(process=index.process_identity(os.getpid())))
        self.modify(lambda v:v['services'][0]['mechanisms'][self.name].update(inode=-1))
        with self.assertRaisesRegex(Refusal,'STALE_SOCKET'):index.resolve(path=self.path)
    def test_missing_socket_registry_drift_and_unknown_name(self):
        self.publish()
        with self.assertRaisesRegex(Refusal,'MECHANISM_UNKNOWN'):index.resolve('unknown.name',path=self.path)
        with self.assertRaisesRegex(Refusal,'MECHANISM_UNKNOWN'):index.resolve('unknown.name',path=self.path,endpoint='effect')
        self.registry.write_text('{"drift":true}')
        with self.assertRaisesRegex(Refusal,'L3_CHANGED'):index.resolve(path=self.path)
        self.socket.close();self.socket_path.unlink()
        with self.assertRaisesRegex(Refusal,'SOCKET_MISSING'):index.resolve(path=self.path)
    def test_untrusted_index_permissions(self):
        self.publish();self.path.chmod(0o666)
        with self.assertRaisesRegex(Refusal,'PERMISSION'):index.resolve(path=self.path)
    def test_malformed_index_and_symlink(self):
        self.publish()
        for raw in ('[]','{','{"schema":"'+index.SCHEMA+'","services":[{}]}'):
            self.path.write_text(raw)
            with self.assertRaisesRegex(Refusal,'SCHEMA'):index.read(self.path)
        self.path.unlink();self.path.symlink_to(self.registry)
        with self.assertRaisesRegex(Refusal,'UNTRUSTED'):index.read(self.path)


class IndexedControl(unittest.TestCase):
    def test_clean_does_not_query_or_handshake_before_disable(self):
        from dcatpfi_tools.registry import main
        route=dict(socket='/private/product.sock',l3_registry='/private/l3.json')
        with patch.object(index,'resolve',return_value=route),patch('dcatpfi_tools.product.invoke',
            return_value=dict(exit_code=0)) as invoke,patch('dcatpfi_tools.sessions.select',
            side_effect=AssertionError('clean must not pull snapshot')),patch('builtins.print'):
            self.assertEqual(main(['disable','18.api_half']),0)
            invoke.assert_called_once_with('/private/product.sock','disable','18.api_half')

    def test_route_does_not_grant_enable(self):
        from dcatpfi_tools.registry import main
        route=dict(socket='/private/product.sock',l3_registry='/private/l3.json')
        with patch.object(index,'resolve',return_value=route),patch('dcatpfi_tools.registry.load',
            side_effect=[{'mechanisms':[]},{'records':[]}]),patch('dcatpfi_tools.registry.validate_metadata'),\
            patch('dcatpfi_tools.registry.resolve',return_value={'mechanism':'18.api_half'}),\
            patch('dcatpfi_tools.sessions.select',return_value=dict(candidates=[],mode='PRODUCT_REGISTERED')),\
            patch('dcatpfi_tools.product.invoke') as invoke,patch('builtins.print'):
            self.assertEqual(main(['enable','18.api_half']),4)
            invoke.assert_not_called()
