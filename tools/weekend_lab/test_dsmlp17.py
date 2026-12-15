import json,unittest,torch,hashlib
from dsmlp_1214 import build
from test_more14 import extract

class Dots(unittest.TestCase):
    def setUp(self):
        e={'torch':torch}
        extract('ds_mlp17.py','def wrap16','def select',e)
        self.run_dot=e['wrap16']

    def test_both_signs(self):
        x=torch.tensor([[127,127,127,127],[-128,-128,-128,-128]],dtype=torch.int8)
        w=torch.full((4,2),127,dtype=torch.int8)
        y=x.int()@w.int()
        altered,info=self.run_dot(x,w,y)
        self.assertEqual(info['k'],2)
        self.assertEqual(info['first'],48387)
        self.assertEqual(info['distinct'],4)
        acc=torch.zeros_like(y)
        for i in range(4):acc=(acc+x[:,i:i+1].int()*w[i:i+1].int()).short().int()
        self.assertTrue(torch.equal(acc,altered))
        self.assertEqual(info['expected'],int(acc[0,0]))
        self.assertTrue(torch.equal(y,x.int()@w.int()))
        with self.assertRaises(AssertionError):self.run_dot(x,w,y+1)
        with self.assertRaises(AssertionError):self.run_dot(x,w,y.float())

    def test_no_overflow(self):
        x=torch.tensor([[127,-127]],dtype=torch.int8)
        w=torch.full((2,5),127,dtype=torch.int8)
        y=x.int()@w.int()
        a,b=self.run_dot(x,w,y)
        self.assertIsNone(b)
        self.assertIs(a,y)

    def test_input(self):
        _,f=build('v41','dsmlp-r1')
        self.assertIn(hashlib.sha256(f['ds_mlp17.py']).hexdigest().encode(),f['routing_probe.py'])
        self.assertIn(b'(39,64)',f['run_window.py'])
        self.assertIn(b'prefix=str(mode if mode in (3,39) else size+1)',f['run_window.py'])
        self.assertIn(b"str(cfg.load_config.load_format)=='dummy'",f['routing_probe.py'])
        self.assertEqual(json.loads(f['fixture.json'])['fixture_for'],[3,39])
if __name__=='__main__':unittest.main()
