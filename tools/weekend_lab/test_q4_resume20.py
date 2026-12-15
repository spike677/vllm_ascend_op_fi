"""Range job invariants. No registry or runtime access."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import q4_resume20 as resume
from q4_ranged19 import CHUNK, G


class Checkpoints(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.data=b'signed-by-layer'
        self.name=hashlib.sha256(self.data).hexdigest()
        self.e=dict(digest='sha256:'+self.name,size=len(self.data))
        self.path=self.root/self.name
        self.path.write_bytes(self.data)
        self.pace=Mock()
        for p in (patch.object(resume,'OUT',self.root),patch.object(resume,'BASE',self.root),
                  patch.object(resume,'available',return_value=[(0,len(self.data))])):
            p.start()
            self.addCleanup(p.stop)

    def test_space_and_tail(self):
        self.assertTrue(resume.room(G,19*G,17*G))
        self.assertFalse(resume.room(G,19*G-1,17*G))
        self.assertFalse(resume.room(G,19*G,17*G-1))
        self.assertEqual(resume.expected([dict(self.e,size=CHUNK+59)]),
                         {(self.name,0):CHUNK,(self.name,CHUNK):59})

    def test_integrity_and_holes(self):
        recorded=resume.scan([self.e],{},self.pace,True)
        self.assertEqual(recorded,{self.name+'/0':self.name})
        self.path.write_bytes(b'x'*len(self.data))
        with self.assertRaisesRegex(RuntimeError,'CHANGED_RANGE'):
            resume.scan([self.e],recorded,self.pace)
        with self.assertRaisesRegex(RuntimeError,'LAYER'):
            resume.scan([self.e],{},self.pace)
        with patch.object(resume,'available',return_value=[]):
            with self.assertRaisesRegex(RuntimeError,'MISSING_RANGE'):
                resume.scan([self.e],recorded,self.pace)
            with self.assertRaisesRegex(RuntimeError,'MISSING'):
                resume.scan([self.e],{},self.pace,True)

    def test_partial_transfer_never_used(self):
        size=len(self.data)
        def bad(*args,**kwargs):
            r=io.BytesIO(b'xyz')
            r.status=206
            r.headers={'Content-Range':f'bytes 0-{size-1}/{size}'}
            return r
        with patch.object(resume.urllib.request,'urlopen',side_effect=bad),patch.object(resume.time,'sleep'),patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError,'UNREAD_RANGE'):
                resume.fetch(self.name,0,size,size,self.pace)
        self.assertEqual(self.path.read_bytes(),self.data)

    def test_dont_schedule_completed_ranges(self):
        from unittest.mock import call
        import json
        (self.root/'ranges.json').write_text(json.dumps(dict(manifest=resume.ARM,range_count=1,
                 hashes={self.name+'/0':self.name})))
        state={'size':len(self.data),'parts':1}
        with patch.object(resume,'status') as status,patch.object(resume,'fetch') as transfer:
            resume.resume(state,[self.e],self.pace)
        transfer.assert_not_called()
        self.assertEqual(state['verified_layers'],1)
        self.assertEqual(status.call_args,call(state,'LAYERS_VERIFIED'))
        self.assertFalse((self.root/'q4a3.tar').exists())

    def test_no_docker_assembly_while_active(self):
        with patch.object(resume,'free',return_value=True),patch.object(resume.subprocess,'check_output',
                  return_value=b'dcat-dedicated-window\n'):
            with self.assertRaisesRegex(RuntimeError,'WINDOW'):
                resume.gap(G)
