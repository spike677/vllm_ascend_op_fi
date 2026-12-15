from unittest import TestCase
from unittest.mock import patch

from sequence_review22 import WIDTHS, idle_status, timeline, pack, sha
from sequence_control22 import ARCHIVE


class Controls(TestCase):
    def test_matching(self):
        s=dict(source=ARCHIVE,widths=list(WIDTHS),prompts=list('abcdefgh'),starts=list(range(114)))
        samples=[dict(started=i+1,ended=i+1.1,cached=0,answers=['ok']*n,
                      prompt_sha256=sha(pack(s['prompts'][:n]))) for i,n in enumerate(WIDTHS*19)]
        self.assertEqual(timeline(samples,s)['answer_count'],247)
        with self.assertRaisesRegex(ValueError,'SCHEDULE_COUNT'):
            timeline(samples[:-1],s)
        for drift in ({'cached':1},{'started':.1},{'answers':[]},{'prompt_sha256':'reordered'}):
            with patch.dict(samples[50], drift), self.assertRaisesRegex(ValueError,'SCHEDULE_ORDER'):
                timeline(samples,s)

    def test_idle(self):
        ids=[dict(rank=i,tp=[0,1]) for i in [0,1]]
        reports=[dict(rank=i,ok=True,value=dict(owner=None,report=dict(idle=True,pins=0))) for i in [0,1]]
        x=dict(identity=ids,service='one',ranks=reports,inflight=0,exit_code=0,active_key=None)
        idle_status(x,x)
        for wrong in ({'ranks':reports[1:]},{'inflight':1},{'service':'two'},{'identity':ids[::-1]}):
            with self.assertRaisesRegex(ValueError,'CONTROL_'):
                idle_status(dict(x,**wrong),x)
        for field,value in [('owner','active'),('report',dict(idle=True,pins=2))]:
            with patch.dict(reports[1]['value'],{field:value}), self.assertRaisesRegex(ValueError,'CONTROL_BINDING'):
                idle_status(x,x)
