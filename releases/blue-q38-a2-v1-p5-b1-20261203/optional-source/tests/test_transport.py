import json
import os
import socket
import threading
import unittest
from types import SimpleNamespace
from dcatpfi_effect.transport import serve_connection
from dcatpfi_effect.cli import SCHEMA


@unittest.skipUnless(hasattr(socket,'SO_PEERCRED'),'Linux deployment Unix peer credentials required')
class Transport(unittest.TestCase):
    def invoke(self,request,callback):
        left,right=socket.socketpair()
        with left,right:
            task=threading.Thread(target=serve_connection,args=(right,SimpleNamespace(command=callback)))
            task.start();left.sendall(json.dumps(request).encode()+b'\n');data=bytearray()
            while not data.endswith(b'\n'):data.extend(left.recv(4096))
            task.join(timeout=2);self.assertFalse(task.is_alive())
        return json.loads(data)

    def test_peer_is_observed_not_accepted_from_json(self):
        observed=[]
        def run(action,name,*,principal,suite):observed.append(principal);return {'fixture':True}
        request=dict(schema=SCHEMA,action='baseline',mechanism='18.api_half',suite='validation4')
        self.assertEqual(self.invoke(request,run)['exit_code'],0)
        self.assertEqual(observed[0]['uid'],os.getuid())
        request['principal']={'uid':0}
        self.assertEqual(self.invoke(request,run)['exit_code'],4)
        self.assertEqual(len(observed),1)

    def test_denied_operator_is_structured_without_running_measurement(self):
        def run(*args,**kwargs):raise PermissionError('EFFECT_TRUSTED_DEPLOYMENT_OPERATOR_REQUIRED')
        request=dict(schema=SCHEMA,action='baseline',mechanism='18.api_half',suite='validation4')
        response=self.invoke(request,run)
        self.assertEqual(response['exit_code'],4)
        self.assertIn('TRUSTED',response['error']['reason'])
