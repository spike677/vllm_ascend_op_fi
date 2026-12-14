import unittest,torch,json
from test_more14 import extract
from dsdest_1214 import build

class Redirect(unittest.TestCase):
    def setUp(self):
        env=dict(torch=torch)
        extract('ds_dest17.py','def private_view','def install',env)
        self.dest=env['private_view']
    def test_private(self):
        x=torch.zeros(64,4,64,dtype=torch.bfloat16)
        out=torch.zeros(64,64,dtype=torch.bfloat16)
        p,v=self.dest(x,out)
        v.fill_(2)
        self.assertTrue(torch.equal(x,torch.zeros_like(x)))
        self.assertEqual(int((p==2).sum()),out.numel())
        self.assertEqual(v.stride(),out.stride())
    def test_reject(self):
        x=torch.zeros(64,4,64,dtype=torch.bfloat16)
        y=torch.zeros(64,64,dtype=torch.bfloat16)
        for view in [x.view(-1)[:4096].view_as(y),y.float(),y[:2],y.T]:
            with self.assertRaises(AssertionError):self.dest(x,view)
    def test_build(self):
        _,f=build('v41','dsdest-r1')
        self.assertIn(b'for mode in (26,):',f['run_window.py'])
        self.assertIn(b'from ds_dest17 import',f['routing_probe.py'])

class Denominator(unittest.TestCase):
    def test_sink(self):
        env=dict(torch=torch)
        extract('ds_mass17.py','def replay','def install',env)
        replay=env['replay']
        q=torch.zeros(2,32,dtype=torch.bfloat16)
        k=torch.ones(1,32,dtype=torch.bfloat16)
        s=torch.tensor([0.,2.])
        base,other,m=replay(q,k,s,1)
        self.assertTrue(torch.equal(base,(1/(1+s.exp()))[:,None].expand_as(q).to(q)))
        self.assertTrue(torch.equal(other,(1/(2+s.exp()))[:,None].expand_as(q).to(q)))
        self.assertNotEqual(float(other[1,0]),float(base[1,0]/2))
        for bad in [torch.tensor([0.]),torch.tensor([float('inf'),0.])]:
            with self.assertRaises(AssertionError):replay(q,k,bad,1)
    def test_plan(self):
        _,f=build('v41','dsmass-r1')
        self.assertIn(b'for mode in (28,):',f['run_window.py'])
        self.assertIn(b'from ds_mass17 import',f['routing_probe.py'])
        self.assertNotIn('ds_dest17.py',f)

    def test_signed_zero(self):
        env=dict(torch=torch)
        extract('ds_mass17.py','def replay','def install',env)
        k=torch.tensor([[-0.,1.]],dtype=torch.bfloat16)
        ref,alt,_=env['replay'](torch.ones_like(k),k,torch.zeros(1),1.)
        self.assertEqual(k.view(torch.int16)[0,0].item(),-32768)
        self.assertEqual(ref.view(torch.int16)[0,0].item(),0)
        self.assertEqual(alt.view(torch.int16)[0,0].item(),0)
