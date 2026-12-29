"""Same installed extension with a real Worker state and two simulated EngineCores."""
import asyncio
import io
import json
import os
from pathlib import Path
import stat
import struct
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

from demoncat.runtime.vllm_ascend.worker_extension import DemonCATWorkerExtension
from dcatpfi_tools import effect_client as client, service_socket
from dcatpfi_tools.effects.control import check_effect_idle
from dcatpfi_tools.effect_worker import EffectWorker, PROTOCOL
from dcatpfi_tools.service_control import Controller
from dcatpfi_tools.service_dedicated import PairedControl
from dcatpfi_tools.service_dedicated_worker import DedicatedWorker
from test_effect_client import Native


class Control(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = self.home = Path(temp.name)
        self.root = home/('a'*32)
        self.root.mkdir()
        (self.root/'open').touch()
        self.native = Native(((0,), (1,)))
        self.raw = []
        self.drop = None
        self.precision = 'norm.output_gain'
        self.finite = 'effect.repeat'
        self.model = {'manifest':'abc'}
        front = dict(engines=[0,1], port=1234)
        engine = NS(engine_core=object(), vllm_config=self.native.workers[0].vllm_config)
        self.d = NS(engine=engine, client=engine.engine_core, front=front, args=NS(),
                    groups={0:[0],1:[1]}, scheduler_callable=lambda:self.utility)
        self.c = NS(d=self.d, service=self.root.name, current=None, timeout=10, lock=asyncio.Lock(),
                    model_release=self.model, gate=NS(root=self.root, quarantined=False), single=False,
                    members=(0,1), boots={'0':'b'*32, '1':'c'*32})
        for w in self.native.workers:
            w._dcat_service_identity = dict(rank=w.rank, boot=self.c.boots[str(w.rank)],
                                            model_release=self.model)
        self.cfg = NS(socket=home/'control.sock',current=home/'current', directory=lambda:self.root)
        self.cfg.current.touch()
        self.env = patch.dict(os.environ, {}, clear=True)
        for p in (self.env, patch.object(Path, 'home', return_value=home),
                  patch('fault_injection.b3.bindings.config.settings',return_value=self.cfg),
                  patch('fault_injection.b3.bindings.config.sampling_family',return_value='q4'),
                  patch('fault_injection.b3.service_model_manifest.service',return_value=NS(receipt=self.model)),
                  patch('dcatpfi_tools.service_dedicated_worker.environment',return_value=self.root),
                  patch('dcatpfi_tools.service_dedicated_worker.scope',return_value=['x']),
                  patch('dcatpfi_tools.b3_public_names.service_public_names',
                        return_value={self.precision:dict(internal_name='x')}),
                  patch('dcatpfi_tools.service_replicas.frontend',return_value=front)):
            p.start()
            self.addCleanup(p.stop)

    async def utility(self, method, name, timeout, args, kwargs):
        assert (method, name) == ('collective_rpc', 'dcat_effect')
        msg = json.loads(args[0])
        self.raw.append(msg)
        rows = [[self.native.call(w,msg)] for w in self.native.workers]
        if msg['action'] == self.drop:
            return rows[:1]
        return rows

    def rpc(self, action, payload):
        return asyncio.run(PairedControl.command(self.c, action, payload))

    def run_cli(self, action, code=0, *, registry=False, request=None):
        text = io.StringIO()
        args = action.split() if action.startswith('list') else [action,self.finite]
        with patch.object(service_socket,'call',side_effect=request or self.rpc), redirect_stdout(text):
            result = client.route(args,registry)
        self.assertEqual(result,code,text.getvalue()[:500])
        self.assertFalse((self.root/'effect.rpc').exists())
        return json.loads(text.getvalue())

    def test_existing_imports_identical(self):
        self.assertIs(DemonCATWorkerExtension, EffectWorker)
        self.assertIs(EffectWorker, DedicatedWorker)

    def test_same_instance_switch(self):
        self.c.current = {'key':1}
        self.assertEqual(self.run_cli('inject',4)['reason'],'EFFECT_PRECISION_ACTIVE')
        self.assertFalse(self.raw)
        self.c.current = None
        for registry in (False, True):
            enabled = self.run_cli('enable' if registry else 'inject',registry=registry)
            self.assertEqual((enabled['confirmation'], enabled['scope']), ('all_groups','auto'))
            self.assertEqual(enabled['transport'],'control.sock')
            self.assertEqual(len(enabled['workers']),2)
            self.assertEqual(asyncio.run(Controller.command(self.c,'enable',{}))['code'],
                             'SERVICE_EFFECT_ACTIVE')
            for w in self.native.workers:
                with self.assertRaisesRegex(ValueError,'SERVICE_EFFECT_ACTIVE'):
                    w.dcat_service('resolve',{})
                with self.assertRaisesRegex(ValueError,'SERVICE_EFFECT_ACTIVE'):
                    w.dcat_visual_step('prepare',{'stamp':{'action':'enable'}})
            self.assertEqual(self.run_cli('query')['phase'],'active')
            closed = self.run_cli('disable' if registry else 'clean',registry=registry)
            self.assertTrue(closed['all_stopped'])
            self.assertIsNone(self.c._effect_key)
            for w in self.native.workers:
                check_effect_idle(w)

    def test_precision_active_on_worker_blocks_before_mutation(self):
        w = self.native.workers[0]
        del w._dcat_service_identity
        w._dcat_binding = NS(key=['live'])
        with patch.dict(os.environ,VLLM_SERVER_DEV_MODE='1'):
            for action in ('preflight','prepare','inject'):
                msg = dict(protocol=PROTOCOL,receipt='f'*32,action=action,generation='e'*32,
                           effect=self.finite,level='high',model='model')
                self.assertEqual(self.native.call(w,msg)['reason'],'EFFECT_PRECISION_ACTIVE')
            w._dcat_binding = NS(isolated=True)
            self.assertEqual(self.native.call(w,msg)['reason'],'RESTART_REQUIRED')
            self.assertFalse(hasattr(w,'_dcat_effect_state'))

    def test_active_or_inflight_worker_never_idle(self):
        for changes in (dict(phase='ready'),dict(phase='stopping'),dict(pending=1),dict(attached=True),
                        dict(hook=object()),dict(last=dict(transfer=dict(pending=True)))):
            w = NS(_dcat_effect_state=NS(**(dict(phase='clean',hook=None)|changes)))
            with self.assertRaisesRegex(ValueError,'SERVICE_EFFECT_ACTIVE'):
                check_effect_idle(w)

    def test_incomplete_preflight_requires_compensation(self):
        self.drop = 'preflight'
        failed = self.run_cli('inject',4)
        self.assertEqual(failed['cleanup']['confirmation'],'all_groups')
        self.assertEqual(failed['cleanup']['phase'],'clean')
        self.assertFalse(any(m['action'] in ('inject','prepare') for m in self.raw))
        self.drop = None
        self.run_cli('inject')
        self.run_cli('clean')

    def test_incomplete_local_clean_keeps_exclusion(self):
        self.run_cli('inject')
        self.drop = 'clean'
        self.assertFalse(self.run_cli('clean',4)['all_stopped'])
        self.assertIsNotNone(self.c._effect_key)
        self.drop = None
        self.assertTrue(self.run_cli('clean')['all_stopped'])

    def test_reply_loss_after_stop_allows_same_key_only(self):
        self.run_cli('inject')
        def lost(action,payload):
            reply = self.rpc(action,payload)
            if payload.get('message',{}).get('action') == 'clean':
                raise TimeoutError()
            return reply
        self.run_cli('clean',4,request=lost)
        self.assertTrue(self.run_cli('clean')['all_stopped'])
        old = self.raw[-1]
        self.run_cli('inject')
        self.assertEqual(self.rpc('effect',dict(run=self.root.name,port=1234,message=old))['code'],'EFFECT_BUSY')
        self.run_cli('clean')

    def test_broadcast_cannot_be_forged(self):
        w = self.native.workers[0]
        msg = dict(protocol=PROTOCOL,action='query',receipt='a'*32,model='model')
        self.assertEqual(self.native.call(w,msg)['reason'],'EFFECT_ISOLATED_INSTANCE_ONLY')
        (self.root/'effect.rpc').write_text(json.dumps(dict(run=self.root.name,request='fake',boots=self.c.boots)))
        self.assertEqual(self.native.call(w,msg)['reason'],'EFFECT_LOCAL_AUTHORITY')
        self.assertFalse(hasattr(w,'_dcat_effect_state'))

    def test_malformed_and_stale_requests_cannot_lock(self):
        for run in (self.root.name,'another'):
            reply = self.rpc('effect',dict(run=run,port=1234,message=dict(action='prepare',protocol=PROTOCOL)))
            self.assertEqual(reply['exit_code'],4)
            self.assertFalse(hasattr(self.c,'_effect_key'))

    def test_quarantine_never_falls_back(self):
        self.c.gate.quarantined = True
        with patch.object(client,'_request',side_effect=AssertionError):
            self.assertEqual(self.run_cli('inject',4)['reason'],'RESTART_REQUIRED')

    def config(self,port):
        p = self.home/client._CONFIG
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(dict(default=dict(port=port,model='model'))))

    def test_both_configs_and_target_mismatch(self):
        self.config(1234)
        listing = self.run_cli('list')
        self.assertIn(self.precision,listing['precision'])
        self.assertIn(self.finite,listing['configured'])
        self.assertNotIn('precision',self.run_cli('list --effects'))
        self.config(5678)
        self.assertEqual(self.run_cli('inject',4)['reason'],'EFFECT_TARGET_DRIFT')

    def test_no_socket_http_first_group_still_requires_archive(self):
        self.config(1234)
        self.cfg.current.unlink()
        for w in self.native.workers:
            del w._dcat_service_identity
        self.native.visible = 'first'
        with patch.object(client,'_request',self.native), patch.dict(os.environ,VLLM_SERVER_DEV_MODE='1'):
            self.assertEqual(self.run_cli('inject',3)['confirmation'],'first_group_only')
            self.assertFalse(self.run_cli('clean',3)['all_stopped'])
            self.assertEqual(self.run_cli('inject',4)['reason'],'EFFECT_CLEAN_REQUIRED')

    def test_untrusted_peer_and_socket_mode(self):
        with patch.object(os,'geteuid',return_value=123,create=True), patch.object(
                service_socket.socket,'SO_PEERCRED',42,create=True), patch.object(
                service_socket,'address',return_value=NS(lstat=lambda:NS(st_mode=stat.S_IFSOCK|0o666,st_uid=123))):
            with self.assertRaisesRegex(ValueError,'SOCKET_PEER'):
                service_socket.peer(NS(getsockopt=lambda *a:struct.pack('3i',1234,456,123)))
            with self.assertRaisesRegex(ValueError,'SOCKET_OWNER'):
                service_socket.call('effect',{})
