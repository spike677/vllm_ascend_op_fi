import contextlib
import io
import json
import os
from pathlib import Path
import socket
import socketserver
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from dcatpfi_tools import service_index, registry, dcat_compat
from dcatpfi_tools.records import digest, section
from dcatpfi_tools.reference_host.session import ReferenceSession


@unittest.skipUnless(os.name=='posix','Real Linux Unix socket fixture')
class IndexedDcat(unittest.TestCase):
    def test_all_five_verbs_without_shell_environment(self):
        name='18.api_half';calls=[]
        client=NS(config=NS(mechanism=name),enabled=False,bound=False,recovery=None,model_failure=None)
        def enable():calls.append('enable');client.bound=True;client.enabled=True;return {'enabled':True}
        def disable():calls.append('disable');client.enabled=False;client.recovery={'restored':True};return client.recovery
        def detach():calls.append('detach');client.bound=False;return {'detached':True}
        client.enable=enable;client.disable=disable;client.detach=detach
        client.status=lambda:dict(enabled=client.enabled)
        client.capabilities=lambda:[dict(rank=r,status='PRODUCT_CANDIDATE',mechanism=name,
            mode='PRODUCT_ACCEPTANCE_ONLY',product_qualified=False,registration_sha256='a'*64,
            range={},named_variant='api_half') for r in (0,1)]
        session=ReferenceSession({name:client},authorize_operator=lambda uid,action:uid==os.getuid())
        with tempfile.TemporaryDirectory(prefix='dc-i-') as td:
            root=Path(td);sock=root/'p.sock';index=root/'index.json';l3=root/'l3.json';cfe=root/'cfe.cnf'
            record=dict(mechanism=name,class_id='A.perturb',deployment_sha256='a'*64,
                mode='PRODUCT_ACCEPTANCE_ONLY',implementation_status='CPU_PASSED',applicability='ACCEPTANCE_REQUIRED')
            record['registration_sha256']=digest(record);l3.write_text(json.dumps({'records':[record]}));l3.chmod(0o600)
            cfe.write_text('[old]\nx=1\n[old]\nx=2\n['+section(name)+']\nmechanism='+name+
                '\n+ = dcatpfi-registry enable $mechanism$\n? = dcatpfi-registry status $mechanism$\n- = dcatpfi-registry disable $mechanism$\n')
            class Handler(socketserver.StreamRequestHandler):
                def handle(self):
                    value=json.loads(self.rfile.readline(65537));calls.append(value['action'])
                    reply=session.dispatch(value,principal=os.getuid())
                    self.wfile.write(json.dumps(reply).encode()+b'\n')
            with socketserver.UnixStreamServer(str(sock),Handler) as server:
                sock.chmod(0o600);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                identity=service_index.publish({name:sock},l3,path=index)
                resolve=service_index.resolve
                def route(mechanism=None):return resolve(mechanism,path=index)
                def execute(argv):return NS(returncode=registry.main(argv[1:]))
                try:
                    with patch.dict(os.environ,{},clear=True),patch.object(service_index,'resolve',side_effect=route),\
                         patch('subprocess.run',side_effect=execute),contextlib.redirect_stdout(io.StringIO()),\
                         contextlib.redirect_stderr(io.StringIO()):
                        for text in ('list fault','show '+name,'inject '+name,'query '+name,'clean '+name):
                            with self.subTest(command=text):self.assertEqual(dcat_compat.main([text,'--cfe',str(cfe)]),0)
                    self.assertFalse(client.bound);self.assertIsNone(session.active)
                    # clean has no list/query in front of it, even with legacy CFE duplicates.
                    self.assertEqual(calls[-3:],['disable','disable','detach'])
                finally:
                    service_index.unpublish(identity,path=index);server.shutdown();thread.join(3)
