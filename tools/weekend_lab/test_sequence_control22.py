import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import sequence_control22 as sequence


class Protocol(unittest.TestCase):
    def setUp(self):
        self.prompts=list('abcdefgh')
        self.doc=dict(source=sequence.ARCHIVE,prompts=self.prompts,widths=list(sequence.WIDTHS),
                      starts=list(range(114)))

    def test_timings_and_widths(self):
        sequence.verify(self.doc,self.prompts)
        for field,value in (('prompts',self.prompts[::-1]), ('widths',[1]*6),
                            ('starts',[0]*114),('starts',list(range(113))),
                            ('starts',[0]*113+[float('nan')]),('source','wrong')):
            with self.assertRaises(ValueError):
                sequence.verify(dict(self.doc,**{field:value}),self.prompts)

    def test_grant_or_worker_drift(self):
        for plain in (True,False):
            calls=[]
            trial=SimpleNamespace(SAMPLE={'prompt':self.prompts},PLAIN=plain,
                    infer=lambda key,b,n:calls.append((key,len(b),n)),save=lambda *a:None,
                    status=lambda:dict(service='boot'))
            with tempfile.TemporaryDirectory() as td:
                target=Path(td)/'times.json'
                target.write_text(json.dumps(self.doc))
                marker=Path(td)/'grant'
                with patch.object(sequence,'Path',return_value=target),patch.object(sequence.time,'sleep'),\
                     patch('service_trial21.PERMIT',marker):
                    opts=(trial,lambda x,id:self.assertEqual(x['service'],id),lambda x:x['service'],lambda _:True)
                    sequence.exercise(*opts)
                    self.assertEqual([v for _,v,_ in calls],list(sequence.WIDTHS)*19)
                    self.assertEqual(len(set(k for k,_,_ in calls)),114)
                    marker.touch()
                    with self.assertRaisesRegex(ValueError,'UNEXPECTED_PERMIT'):
                        sequence.exercise(*opts)
                    self.assertEqual(len(calls),114)


if __name__=='__main__':
    unittest.main()
