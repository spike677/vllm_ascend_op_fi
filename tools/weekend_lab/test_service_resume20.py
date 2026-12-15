"""The offline fixture contains no injected code or Worker state."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


class Resume(unittest.TestCase):
    def setUp(self):
        driver=SimpleNamespace(check=check,status=None,ARGS=['--enforce-eager'])
        with patch.dict(sys.modules,{'service_probe20':driver}):
            import service_window_controller as controller
            self.c=controller
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)
        self.r=root
        self.state=dict(service='s',active_key=None,inflight=0,exit_code=0,
                        identity=[dict(rank=i,tp=[5,2],boot=str(i),software=dict(sha256='v')) for i in (5,2)],
                        ranks=[dict(rank=i,ok=True,value=dict(owner=None,report=dict(idle=True,pins=0)))
                               for i in (5,2)])
        for item in (patch.object(controller,'EVIDENCE',root),
                     patch.object(controller,'status',side_effect=lambda:self.state),
                     patch.object(controller,'sha',side_effect=lambda p:'build' if p.parent.as_posix().endswith('/trial')
                                  else p.read_text())):
            item.start()
            self.addCleanup(item.stop)
        self.session=self.c.receipt_id(self.state)
        self.marker=root/'last-state.json'

    def test_release_requires_socket_only_with_plugin(self):
        with patch.dict(self.c.os.environ,{},clear=True), patch.object(self.c.os.path,'lexists',return_value=False) as lexists:
            self.assertTrue(self.c.control_absent(True))
            lexists.assert_called_once_with(Path('/tmp/dcatpfi/control.sock'))
            with self.assertRaises(KeyError):
                self.c.control_absent(False)
            self.c.os.environ['DCAT_SERVICE_SOCKET']=str(self.r/'control')
            with self.assertRaisesRegex(ValueError,'UNEXPECTED_CONTROL_ENV'):
                self.c.control_absent(True)
            lexists.return_value=True
            self.assertFalse(self.c.control_absent(False))
            lexists.assert_called_with(self.r/'control')

    def test_original_serve_preserves_all_arguments(self):
        from service_plain_review20 import EXTRA, original_args
        plain=['vllm','serve','/model','--enforce-eager','--max-num-seqs','8']
        original_args(plain,plain+EXTRA)
        for argv in (plain[:-1]+['1']+EXTRA,plain+EXTRA[:-2],plain+EXTRA+EXTRA):
            with self.assertRaisesRegex(ValueError,'SERVE_ARGUMENTS'):
                original_args(plain,argv)

    def test_before_write(self):
        self.assertEqual(self.c.safe_resume(self.session,self.marker),'no_intent')
        for stage in ('opening','active','closing','unknown'):
            self.marker.write_text(json.dumps(dict(stage=stage,deployment=self.session)))
            with self.assertRaisesRegex(ValueError,'UNKNOWN_EXECUTOR'):
                self.c.safe_resume(self.session,self.marker)

    def test_no_takeover(self):
        for change in (dict(service='other'),dict(active_key={'owner':'other'}),dict(inflight=1),
                       dict(exit_code=5),dict(ranks=[])):
            with patch.dict(self.state,change):
                with self.assertRaises(ValueError):
                    self.c.safe_resume(self.session,self.marker)
        for field in ('boot','software','tp'):
            bad=copy.deepcopy(self.state)
            bad['identity'][0][field]='drift'
            with self.assertRaises(ValueError):
                self.c.idle(bad,self.session)
        self.state['ranks'][1]['value']['report']['pins']=1
        with self.assertRaisesRegex(ValueError,'ACTIVE_BINDING'):
            self.c.safe_resume(self.session,self.marker)

    def test_complete_only_after_proofs(self):
        folder=self.r/'attempt-0'/'x-dcat'
        folder.mkdir(parents=True)
        proof={}
        for k in ('open','base','close','restored','idle'):
            raw=json.dumps(dict(recovery_proven=True,ranks=[dict(idle_audit=True,bytes_verified=True)]*2))
            (folder/(k+'.json')).write_text(raw)
            proof[k]=raw
        self.marker.write_text(json.dumps(dict(stage='restored',deployment=self.session,
                                               folder='attempt-0/x-dcat',proof=proof)))
        with self.assertRaisesRegex(ValueError,'OFFLINE_REVIEW'):
            self.c.safe_resume(self.session,self.marker)
        (self.r/'checkpoint-x-dcat.json').write_text('{}')
        self.assertEqual(self.c.safe_resume(self.session,self.marker),'restored')
        (folder/'close.json').write_text('changed')
        with self.assertRaisesRegex(ValueError,'CLOSE_RECORD'):
            self.c.safe_resume(self.session,self.marker)
