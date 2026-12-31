"""Precision CLI transport phases and native launch configuration (no device)."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, MagicMock

from dcatpfi_tools import records, service_entry, service_socket as uds
from dcatpfi_tools import service_dedicated_gate as gate
from fault_injection.b3.bindings import config
from fault_injection.b3 import service_model_manifest as models


class ControlEdges(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.dict(os.environ))
        for key in tuple(os.environ):
            if key.startswith('DCAT_') or key == 'HOME':
                del os.environ[key]
        os.environ.update(USERPROFILE=str(self.root), DCAT_B3_OPERATIONS=str(self.root/'records'))
        if Path(uds.__file__).resolve().parents[1] == Path(__file__).resolve().parents[2]:
            # A bare source checkout has no installed distribution metadata.
            self.enterContext(patch('dcatpfi_tools.service_install.check_owners'))
        for cached in (config._load, config._default, models._pin):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def receipt(self, *args, registry=False, unknown=False):
        out = StringIO()
        tool = 'dcatpfi-registry' if registry else 'dcat'
        with patch.object(sys,'argv',[tool,*args]), redirect_stdout(out):
            rc = service_entry.run(registry)
        self.assertEqual(rc, 5 if unknown else 4, out.getvalue())
        self.assertIn('JSON_FILE=',out.getvalue())
        record = json.loads(Path(out.getvalue().split('JSON_FILE=')[-1].strip()).read_bytes())
        self.assertEqual(record['exit_code'],rc)
        self.assertIs(record['control_transport_error'],True)
        self.assertIs(record['status_unknown' if unknown else 'state_unchanged'],True)
        self.assertNotIn('state_unchanged' if unknown else 'status_unknown',record)
        return record

    def test_without_service_home(self):
        self.assertEqual(len(records._CLI_COMPAT),7)
        for command, public in records._CLI_COMPAT.items():
            for reg in (True,False):
                data = self.receipt('status' if reg else 'query',command,registry=reg)
                self.assertEqual(data['public_name'],public)
                self.assertEqual(data['code'],'SERVICE_LOCAL_SOCKET_REQUIRED')
        for verb in ('list','show','inject','clean'):
            args = [verb] if verb=='list' else [verb,'norm.output_gain']
            self.assertEqual(self.receipt(*args)['code'],'SERVICE_LOCAL_SOCKET_REQUIRED')

    def test_config_failure_gets_a_receipt(self):
        os.environ['DCAT_CONFIG'] = str(self.root/'absent.json')
        for reg in (True,False):
            data = self.receipt('enable' if reg else 'inject','norm.output_gain',registry=reg)
            self.assertEqual(data['code'],'PRECISION_CONFIG_PATH')

    def client(self):
        path = MagicMock()
        path.lstat.return_value = NS(st_mode=stat.S_IFSOCK|0o600,st_uid=7)
        self.enterContext(patch.object(uds,'address',return_value=path))
        self.enterContext(patch.object(os,'geteuid',return_value=7,create=True))
        self.enterContext(patch.object(uds.socket,'AF_UNIX',1,create=True))
        sock = MagicMock()
        self.enterContext(patch.object(uds.socket,'socket',return_value=sock))
        return path, sock.__enter__.return_value

    def test_failures_before_send(self):
        path, sock = self.client()
        name = 'norm.output_gain'
        for exc in (FileNotFoundError('missing'),PermissionError('private'),ConnectionRefusedError('dead')):
            sock.connect.side_effect = exc
            self.assertEqual(self.receipt('inject',name)['code'],str(exc))
        sock.connect.side_effect = None
        path.lstat.return_value.st_mode |= 0o004
        self.assertEqual(self.receipt('inject',name)['code'],'SERVICE_SOCKET_OWNER')
        path.lstat.return_value.st_mode &= ~0o004
        with patch.object(uds,'MAX_REQUEST',1):
            self.assertEqual(self.receipt('inject',name)['code'],'SERVICE_CONTROL_REQUEST_SIZE')
        sock.sendall.assert_not_called()
        sock.sendall.side_effect = BrokenPipeError('not sent')
        self.assertEqual(self.receipt('enable',name,registry=True)['code'],'not sent')

    def test_lost_reply_depends_on_actual_rpc(self):
        _, sock = self.client()
        name = 'norm.output_gain'
        def reply(body):
            sock.makefile.return_value = BytesIO(body)
        for body,code in ((b'{','SERVICE_INCOMPLETE_REPLY_CHECK_STATUS'),
                          (b'invalid\n','SERVICE_UNKNOWN_REPLY_CHECK_STATUS'),
                          (b'[]\n','SERVICE_UNKNOWN_REPLY_CHECK_STATUS')):
            for args in (['list'],['show',name],['query',name],['clean',name],['inject',name]):
                reply(body)
                data = self.receipt(*args,unknown=args[0]=='inject')
                self.assertEqual(data['code'],code)
                action = json.loads(sock.sendall.call_args.args[0])['action']
                if args[0]=='clean':
                    self.assertEqual(action,'status')
        sock.makefile.side_effect = ConnectionResetError('lost')
        self.assertEqual(self.receipt('inject',name,unknown=True)['code'],'lost')
        self.assertEqual(self.receipt('query',name)['code'],'lost')
        # Only the second RPC of a named disable mutates state.
        from dcatpfi_tools.b3_public_names import service_commands
        key = service_commands()[name]['internal_name']
        status = dict(exit_code=0,ranks=[dict(value=dict(recipe=dict(name=key),owner='test'))])
        sock.makefile.side_effect = [BytesIO(json.dumps(status).encode()+b'\n'),BytesIO(b'')]
        self.receipt('disable',name,registry=True,unknown=True)
        self.assertEqual(json.loads(sock.sendall.call_args.args[0])['action'],'clean')

    def test_manifest_digest_is_pinned_when_omitted(self):
        model = self.root/'model.json'
        model.write_bytes(b'{"profile":"v41"}\n')
        digest = sha256(model.read_bytes()).hexdigest()
        for i, fields in enumerate(({},dict(model_sha256=digest),dict(model_sha256='0'*64),
                                    dict(model_sha256=None),dict(model_sha256='bad'))):
            cfg = self.root/f'{i}.json'
            cfg.write_text(json.dumps(dict(model=model.name,**fields)))
            if i < 2:
                self.assertEqual(config._load(cfg).digest,digest)
            else:
                with self.assertRaisesRegex(ValueError,'MODEL_DIGEST|PRECISION_CONFIG'):
                    config._load(cfg)

    def test_native_business_middleware(self):
        with patch.object(gate,'settings',return_value=object()):
            for chain in ([gate.ENTRY,'business.A'],['business.B',gate.ENTRY,'business.A']):
                app = NS(state=NS(args=NS(middleware=chain)))
                self.assertEqual(gate.declared_middlewares(app.state.args,None),tuple(chain))
                self.assertIsNone(gate.bind_ingress(app,None,None))
            for chain in ([],['business.A'],[gate.ENTRY,'business.A',gate.ENTRY]):
                with self.assertRaisesRegex((ValueError,RuntimeError),'PRIVATE_LOCAL_PAIR'):
                    gate.declared_middlewares(NS(middleware=chain),None)
