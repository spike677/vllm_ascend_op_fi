import unittest,torch,json
from test_more14 import extract
from dsrope_1214 import build

class Position(unittest.TestCase):
    def setUp(self):
        env={}
        extract('ds_rope17.py','def rewrite','def install',env)
        self.change=env['rewrite']
    def test_boundary(self):
        t=torch.arange(4098)
        x,c,s=self.change(6,t,t+3,-t)
        self.assertIs(x,t)
        self.assertEqual(c[-3:].tolist(),[4098,3,4])
        self.assertEqual(s[-3:].tolist(),[-4095,0,-1])
        self.assertTrue(torch.equal(s[:4096],-t[:4096]))
        with self.assertRaises(AssertionError):self.change(6,t,t[:64],t)
    def test_view(self):
        x=torch.zeros(64,1,1,512)
        c=torch.zeros(64)
        y,a,b=self.change(15,x,c,c)
        y.add_(1)
        self.assertEqual(x.sum().item(),0)
        self.assertIs(a,c)
        self.assertIs(b,c)
        with self.assertRaises(AssertionError):self.change(22,x,c,c)
    def test_plan(self):
        _,f=build('v41','dsrope-r1')
        self.assertIn(b'if mode==15 else 4098',f['run_window.py'])
        self.assertEqual(json.loads(f['launch.json']).count('8192'),2)

    def test_previous_row(self):
        from dsrow_1214 import build
        _,pkg=build('v41','dsrow-r1')
        src=pkg['ds_rope17.py'].decode()
        env={}
        exec(src[src.index('def rewrite'):src.index('def install')],env)
        t=torch.arange(64)
        _,c,s=env['rewrite'](22,t,t,-t)
        self.assertEqual(c.tolist(),list(range(63))+[62])
        self.assertEqual(s.tolist(),[-i for i in range(63)]+[-62])
        self.assertIn(b'for mode in (22,):',pkg['run_window.py'])
