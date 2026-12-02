"""Real Unix transport and subprocess CLI tests; these are CPU fixtures only."""
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from dcatpfi_tools import product, sessions
from dcatpfi_tools.records import Refusal
from demoncat.runtime.vllm_ascend.worker_extension.product_cli import TrustedProductSession


@unittest.skipUnless(os.name == 'posix', 'Unix socket ownership and modes require Linux')
class UnixProductSession(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='dc-sock-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = str(self.root / 'service.sock')
        self.client = SimpleNamespace(config=SimpleNamespace(mechanism='18.api_half'), bound=True)
        self.enabled = False
        self.client.capabilities = lambda: [dict(rank=r, status='PRODUCT_CANDIDATE',
            mechanism='18.api_half', mode='PRODUCT_REGISTERED', product_qualified=True,
            registration_sha256='a'*64, range={}, named_variant='api_half',
            registration_issue=None, external_provider=None) for r in (0, 1)]
        self.client.enable = lambda: dict(enabled=True)
        self.client.status = lambda: dict(enabled=True, requests=[])
        self.client.disable = lambda: dict(resources_zero=True)
        self.client.detach = lambda: dict(detached=True)
        self.session = TrustedProductSession({'p': self.client}, authorize_operator=lambda p, a: p == 'test-peer')
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.path)
        os.chmod(self.path, 0o660)
        # Protocol forbids group/world-writable socket in this deployment contract.
        os.chmod(self.path, 0o600)
        self.server.listen(8)
        self.server.settimeout(0.1)
        self.stop = threading.Event()
        self.errors = []
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()
        self.addCleanup(self.shutdown)
        self.cli = self.root / 'dcatpfi-product'
        self.cli.write_text('#!' + sys.executable + '\nfrom dcatpfi_tools.product import main\nraise SystemExit(main())\n')
        self.cli.chmod(0o700)
        repo = Path(__file__).resolve().parents[2]
        self.env = patch.dict(os.environ, {'PYTHONPATH': str(repo)+os.pathsep+str(repo/'src'), 'DEMONCAT_RUNTIME_DIR': str(self.root/'run')})
        self.env.start()
        self.addCleanup(self.env.stop)

    def serve(self):
        while not self.stop.is_set():
            try:
                connection, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                with connection:
                    connection.settimeout(3)
                    data = connection.makefile('rb').readline(1048577)
                    reply = self.session.dispatch(json.loads(data), principal='test-peer')
                    connection.sendall(json.dumps(reply).encode()+b'\n')
            except Exception as e:
                self.errors.append(repr(e))

    def shutdown(self):
        self.stop.set()
        self.server.close()
        self.thread.join(2)
        self.assertFalse(self.thread.is_alive())
        self.assertEqual(self.errors, [])

    def test_cli_session_file_and_full_control_roundtrip(self):
        row = sessions.write_session(self.path, 'test', str(self.cli), [])
        file = sessions.directory()/'test.json'
        self.assertEqual(file.stat().st_mode & 0o777, 0o640)
        self.assertEqual(file.parent.stat().st_mode & 0o777, 0o750)
        self.assertEqual(sessions.select(name='test', cli=str(self.cli))['deployment_sha256'], row['deployment_sha256'])
        self.assertEqual(sessions.invoke(str(self.cli), self.path, 'enable', '18.api_half')['exit_code'], 0)
        self.assertEqual(sessions.invoke(str(self.cli), self.path, 'status')['mechanism'], '18.api_half')
        result = sessions.invoke(str(self.cli), self.path, 'disable')
        self.assertTrue(result['recovery']['resources_zero'])
        self.assertTrue(result['detach']['detached'])

    def test_refusal_preserves_server_and_unknown_mechanism_cannot_enable(self):
        with self.assertRaises(Refusal) as caught:
            sessions.invoke(str(self.cli), self.path, 'enable', '99')
        self.assertEqual(caught.exception.code, 4)
        self.assertIsNone(self.session.active)
        self.assertEqual(product.invoke(self.path, 'list')['exit_code'], 0)

    def test_rank_identity_drift_fails_protocol(self):
        old = self.client.capabilities
        self.client.capabilities = lambda: [old()[0], dict(old()[1], registration_sha256='b'*64)]
        with self.assertRaises(Refusal):
            sessions.handshake(str(self.cli), self.path)

    def test_real_status_above_old_one_mib_limit_is_not_truncated(self):
        payload='e'*(1024*1024+128)
        self.client.status=lambda:dict(enabled=True,requests=[],evidence=payload)
        sessions.invoke(str(self.cli),self.path,'enable','18.api_half')
        out=sessions.invoke(str(self.cli),self.path,'status')
        self.assertIn(payload,json.dumps(out))

    def test_transport_limit_remains_explicit(self):
        self.client.status=lambda:dict(enabled=True,requests=[],evidence='e'*4096)
        sessions.invoke(str(self.cli),self.path,'enable','18.api_half')
        with patch.object(product,'LIMIT',1024),self.assertRaisesRegex(RuntimeError,'BOUND_EXCEEDED'):
            product.invoke(self.path,'status')

    def test_socket_permissions_and_symlink_refused(self):
        os.chmod(self.path, 0o666)
        with self.assertRaises(Refusal):sessions.socket_stat(self.path)
        os.chmod(self.path, 0o600)
        alias = self.root/'alias.sock'
        alias.symlink_to(self.path)
        with self.assertRaises(Refusal):sessions.socket_stat(alias)

    def test_stale_session_and_multiple_sessions_refused(self):
        sessions.write_session(self.path, 'one', str(self.cli), [])
        sessions.write_session(self.path, 'two', str(self.cli), [])
        with self.assertRaises(Refusal) as caught:sessions.select(cli=str(self.cli))
        self.assertEqual(caught.exception.code, 2)
        file = sessions.directory()/'one.json'
        row = json.loads(file.read_bytes());row['socket_inode'] += 1
        file.write_text(json.dumps(row))
        with self.assertRaisesRegex(Refusal, 'SESSION_STALE'):sessions.read_session(file)


if __name__ == '__main__':unittest.main()
