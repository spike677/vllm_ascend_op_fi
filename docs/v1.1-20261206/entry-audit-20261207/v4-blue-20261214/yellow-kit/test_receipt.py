import unittest,contextlib,io,tempfile
from pathlib import Path
from receipt import emit,parse
from geometry import predict

class TestText(unittest.TestCase):
    def make(self,mutate=False):
        counts=dict(writes=4,reads=4,changed=1,failures=0)
        rows={i:dict(status='PASS',geometry=g,LOGITS=counts,TP=counts) for i,g in enumerate(predict('v4',8,8))}
        if mutate:rows[3]['geometry']['experts'][1]+=1
        s=io.StringIO()
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(s):
            emit(Path(t),'v4','tools',{k:dict(status='PASS',count=8,before=[1]*4,fault=[2]*4,after=[1]*4,tokens=[1]*4)
                 for k in ('BASE','LOGITS','TP')},rows)
        return s.getvalue()
    def test_accept(self):
        self.assertEqual(parse(self.make())['status'],'REVIEW_REQUIRED')
    def test_geometry(self):
        self.assertIn('GEOMETRY_3',parse(self.make(True))['differences'])
    def test_tamper(self):
        text=self.make()
        for s in (text.replace('WORKER_3','WORKER_2'),text.replace('WORKER_4',''),text.replace('PASS','FAIL')):
            with self.assertRaises(RuntimeError):parse(s)
    def test_failed(self):
        s=io.StringIO()
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(s):
            emit(Path(t),'v41','tools',{}, {},'Error\n'*300)
        self.assertEqual(len(parse(s.getvalue())['errors']),20)
        self.assertLess(len(s.getvalue().splitlines()),200)
if __name__=='__main__':unittest.main()
