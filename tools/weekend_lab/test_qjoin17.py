import hashlib,json,unittest
from types import SimpleNamespace as NS
import torch
from test_more14 import extract
from qchecks17 import validate
from pack_qplus17 import profile
from dcatpfi_tools.address_ranges import overlap

class QJoin(unittest.TestCase):
    def test_private_bytes(self):
        e=dict(torch=torch)
        extract('qdest17.py','def private','def install',e)
        x=torch.ones(1,8192,dtype=torch.bfloat16)
        y=torch.ones(1,8,256,dtype=torch.bfloat16)
        clone,view=e['private'](x,y)
        view.zero_()
        self.assertTrue(torch.equal(x,torch.ones_like(x)))
        self.assertTrue(torch.equal(clone[:,2048:],x[:,2048:]))
        self.assertEqual(int(torch.count_nonzero(clone[:,:2048])),0)
        with self.assertRaises(AssertionError):e['private'](x,x[:,:2048].view_as(y))
        with self.assertRaises(AssertionError):e['private'](x,y.float())

    def test_profile(self):
        p=profile()
        self.assertEqual(json.loads(p['qkv-site.json'])['rows'],[7,26])
        self.assertIn(b'validate(mode,w,',p['series.py'])
        for k,h in json.loads(p['checksums.json']).items():self.assertEqual(hashlib.sha256(p[k]).hexdigest(),h)

    def test_mlp(self):
        class M:
            def forward(self,x):return x
        class G:
            def combine(self,x,prev,inj):return x+prev
            def combine_and_mix(self,x,prev,inj):return self.combine(x,prev,inj),x,None
        m,g=M(),G()
        e=dict(torch=torch,hashlib=hashlib,overlap=overlap,targets=lambda model:(m,g),PARENT='language_model.model.layers.')
        extract('projection_probe.py','def same','class Projection',e)
        extract('routing_probe.py','def digest','def router_noise',e)
        extract('routing_probe.py','class Pins','def install',e)
        extract('qmlp17.py','def install','#__end__',e)
        for live in (False,True):
            pins=e['Pins']()
            w=dict(calls=0,reads=0,writes=0,changed=0,restored=False,mode=7,site='language_model.model.layers.3.mlp',steps=[],proof=[])
            e['install'](None,w,pins,live)
            x=torch.ones(127,2048,dtype=torch.bfloat16)
            y=m.forward(x)
            z=g.combine_and_mix(x,y,None)
            self.assertTrue(torch.equal(z[0],x*(1 if live else 2)))
            pins.remove()
            w['restored']=True
            validate(7,w,live)
            w['steps'][0]['seen']='corrupt'
            with self.assertRaises(AssertionError):validate(7,w,live)
            self.assertNotIn('forward',vars(m))
if __name__=='__main__':unittest.main()
