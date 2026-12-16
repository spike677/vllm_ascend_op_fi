"""No external connections or device operations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import v41_continue57 as m

p=m.p


class Supervision(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        for mod,name,value in ((p,'STEP',2),(p.shutil,'disk_usage',lambda x:NS(free=2**40))):
            mock=patch.object(mod,name,value)
            mock.start()
            self.addCleanup(mock.stop)
        self.data=b'abcdef'
        self.layers=[{'digest':p.sha(self.data),'size':len(self.data)}]
        m.write(self.root,'ranges.json',{'manifest':p.DIGEST,'parts':{},'bytes':0})
        m.write(self.root,'server-result.json',dict(status='FAILED',pull_exited=True,
                present=False,manifest=p.DIGEST,config=p.CONFIG))
        self.observed=[]
        self.calls=[]

    def renew(self,f,**kw):
        return m.renew(self.root,1,self.layers,lambda phase,**row:self.observed.append((phase,row)),
                       'DOWNLOAD_BUDGET',transfer=f,sleep=lambda s:None,**kw)

    def test_interrupted_in_part_then_backoff_then_resume(self):
        def action(layer,a,b,end):
            self.calls.append(a)
            if len(self.calls)==2:
                raise ValueError('DOWNLOAD_BUDGET')
            if len(self.calls)==3:
                raise ValueError(m.NETWORK)
            return self.data[a:b]
        self.assertEqual(self.renew(action),'VERIFIED')
        self.assertEqual(self.calls,[0,2,2,2,4])
        self.assertEqual([r['from_parts'] for k,r in self.observed if k=='transferring'],[0,1,1])
        self.assertIn('backoff',dict(self.observed))
        self.assertFalse((self.root/'active.pid').exists())

    def test_time_budget_end_at_boundary(self):
        t=[0]
        def action(layer,a,b,end):
            self.calls.append(a)
            t[0]+=2
            return self.data[a:b]
        with patch.object(m.time,'monotonic',side_effect=lambda:t[0]):
            self.assertEqual(self.renew(action),'VERIFIED')
        self.assertEqual(self.calls,[0,2,4])
        self.assertEqual(len(self.observed),3)

    def test_pause_beats_rollover(self):
        def action(layer,a,b,end):
            self.calls.append(a)
            (self.root/'pause').touch()
            return self.data[a:b]
        self.assertEqual(self.renew(action),'MANUAL_PAUSE')
        self.assertEqual(self.calls,[0])
        self.assertEqual(self.renew(action),'MANUAL_PAUSE')
        self.assertEqual(len(self.observed),1)

    def test_single_owner(self):
        for name in ('active.pid','monitor.pid'):
            with m.lock(self.root/name):
                with self.assertRaises(FileExistsError),m.lock(self.root/name):
                    self.fail()
                self.assertTrue((self.root/name).is_file())

    def test_space_and_integrity_block_without_retry(self):
        with patch.object(p.shutil,'disk_usage',return_value=NS(free=1)):
            self.assertEqual(self.renew(None),'SPACE')
        with self.assertRaisesRegex(ValueError,'COMPRESSED_LAYER'):
            self.renew(lambda *a:b'xy')
        self.assertEqual(len(self.observed),1)
        f=next(k for k in self.root.iterdir() if k.name.startswith(self.layers[0]['digest'][7:]))
        f.write_bytes(b'zz')
        with self.assertRaisesRegex(ValueError,'RECHECK_PART'):
            self.renew(lambda *a:self.fail())

    def test_legacy_exit_requires_released_lock(self):
        owner=self.root/'active.pid'
        owner.write_text('123')
        state=dict(pid=123,manifest=p.DIGEST,updated=7201,phase='paused')
        m.write(self.root,'ranges.json',state)
        def ended(*_):
            owner.unlink()
            return ()
        def finish(fn):return m.old_finished(self.root,123,116444736000000000,None,fn)
        with self.assertRaisesRegex(ValueError,'UNCLEARED_LOCK'):
            finish(lambda *_:())
        self.assertEqual(finish(ended),'DOWNLOAD_BUDGET')
        self.assertEqual(m.classify(state,self.root/'pause',legacy=True,elapsed=20),'MANUAL_PAUSE')

    def test_probes_fail_closed_and_secrets_not_logged(self):
        def disagree(h,layer,a,b,end,stop):
            return (b'j' if h==m.HOSTS[0] else b'k')*(b-a)
        with patch.object(m,'PROBE',1):
            with self.assertRaisesRegex(ValueError,'MIRROR_MISMATCH'):
                m.Transfer(self.root,disagree)(self.layers[0],0,4,m.time.monotonic()+30)
        def transport(h,layer,a,b,end,stop):
            if h==m.HOSTS[0]:raise TimeoutError('https://private/redacted')
            return self.data[a:b]
        self.assertEqual(m.Transfer(self.root,transport)(self.layers[0],0,2,m.time.monotonic()+30),b'ab')
        log=(self.root/'transfers.jsonl').read_text()
        self.assertNotIn('private',log)
        self.assertIn('TimeoutError',log)

    def test_choose_only_consistently_faster(self):
        a,b=m.HOSTS
        self.assertEqual(m.choose({a:[5,7],b:[9,10]}),b)
        self.assertEqual(m.choose({a:[5,7],b:[6,30]}),a)
        self.assertEqual(m.choose({a:[5,7],b:[10]}),a)
