import contextlib, io, json, tempfile, unittest
from pathlib import Path
from subprocess import CompletedProcess as Resp, TimeoutExpired
from unittest.mock import Mock
from card_scan import inventory, preflight

CID='a'*64
def state(status='running',devices=()):
    return Resp([],0,json.dumps([dict(Id=CID,State=dict(Status=status,Pid=73,Running=status=='running'),
        HostConfig=dict(Devices=[dict(PathOnHost='/dev/davinci'+str(d)) for d in devices]))]),'')
def scan(*results):
    return Mock(side_effect=[Resp([],0,CID,'')]+list(results))

class TestScan(unittest.TestCase):
    def test_complete(self):
        r=scan(state(),Resp([],0,'PID\n73\n102\n',''))
        self.assertEqual(inventory(r)[0][0][1],{73,102})
    def test_mapped_but_in_use(self):
        with tempfile.TemporaryDirectory() as dst, contextlib.redirect_stderr(io.StringIO()):
            with unittest.mock.patch('card_scan.passive',return_value=True):
                r=scan(state('running',[2,5]),Resp([],0,'PID 73',''),Resp([],0,'73',''))
                with self.assertRaisesRegex(RuntimeError,'OPEN_DEVICE'):preflight(dst,r)
                r=scan(state('running',[2,5]),Resp([],0,'PID 73',''),Resp([],1,'',''),Resp([],1,'',''))
                self.assertEqual(preflight(dst,r)['passive_shells'],1)
    def test_exit_race(self):
        for fresh in (state('exited'), Resp([],1,'[]','Error: No such object: '+CID)):
            r=scan(state(),Resp([],1,'','conflict'),fresh)
            self.assertEqual(inventory(r),([],[CID]))
    def test_invalid_must_alert(self):
        for seq in ([state(),Resp([],1,'','failure'),state()],
                    [state(),TimeoutExpired('top',12)],
                    [state(),Resp([],0,'PID\n72','')],
                    [state(),Resp([],0,'','')],
                    [state(),Resp([],1,'','gone'),Resp([],1,'','daemon down')],
                    [state('running',[2,4]),Resp([],0,'PID\n73','')]):
            r=scan(*seq)
            with tempfile.TemporaryDirectory() as dst, contextlib.redirect_stderr(io.StringIO()) as output:
                with self.assertRaises((ValueError,RuntimeError,TimeoutExpired)):preflight(dst,r)
                self.assertIn('CARD_SCAN_ALERT',output.getvalue())
                msg=json.loads((Path(dst)/'card-alerts.jsonl').read_text())
                self.assertEqual(msg['action'],'STOP_NEW_WINDOWS')
                self.assertTrue(all(c.args[0][1] in ('ps','inspect','top') for c in r.call_args_list))
