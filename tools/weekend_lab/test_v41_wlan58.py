"""Exercise local route proof and the old-owner handoff without a network."""
import contextlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import v41_wlan58 as w


class Switch(unittest.TestCase):
    def test_only_three_sustained_samples_pass(self):
        x=dict(verified=True,host='quay.io',size=w.p.STEP,bps=w.p.STEP/20,seconds=20)
        self.assertTrue(w.preferred([x]*3,w.p.STEP/40))
        self.assertFalse(w.preferred([x]*2,w.p.STEP/40))
        for b in (dict(verified=False),dict(size=100),dict(host='mirror'),
                  dict(seconds=60,bps=w.p.STEP/60)):
            self.assertFalse(w.preferred([x,x,dict(x,**b)],w.p.STEP/40))

    def test_handover_preserves_manual_pause_and_never_steals_lock(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            pause=root/'pause'
            old,watcher=(101,5),(220,7)
            for name,val in [('active.pid','101'),('monitor.pid','220')]:
                (root/name).write_text(val)
            w.m.write(root,'monitor.json',dict(owner=101,pid=220,phase='watching'))
            state=dict(manifest=w.p.DIGEST,pid=101,finished=20,parts={})
            w.m.write(root,'ranges.json',state)
            def step(pid,created):
                yield
                self.assertTrue(pause.exists())
                if pid==220:
                    (root/'monitor.pid').unlink()
                    w.m.write(root,'monitor.json',dict(reason='MANUAL_PAUSE'))
                else:
                    (root/'active.pid').unlink()
                    w.m.write(root,'ranges.json',dict(state,phase='paused',finished=21))
            wait=contextlib.contextmanager(w.wait_for_pair)
            with patch.object(w.m,'identity',step):
                pause.write_text('operator')
                with self.assertRaises(FileExistsError),wait(root,old,watcher,lambda *a,**kw:None):
                    self.fail()
                self.assertEqual(pause.read_text(),'operator')
                pause.unlink()
                with wait(root,old,watcher,lambda *a,**kw:None) as state:
                    self.assertEqual(state['finished'],21)
                    self.assertFalse(pause.exists())
                    self.assertFalse((root/'active.pid').exists())
                    self.assertTrue((root/'monitor.pid').exists())

    def test_reset_network_on_error(self):
        with TemporaryDirectory() as d,patch.object(w,'wlan',return_value={'Name':'WLAN'}):
            r=w.Route(Path(d),dict(bps=1))
            layer=dict(digest='ab')
            with patch.object(r,'attempt',side_effect=[(None,0),(b'ok',40)]):
                self.assertEqual(r(layer,0,2,3),b'ok')
                self.assertEqual(r.decision,'default')
                self.assertIsNone(r.wire)
