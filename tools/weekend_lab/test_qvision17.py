import hashlib,json,unittest,torch
from torch import nn
from qvision17 import operands,install,digest
from qvision_1214 import build
from test_more14 import extract

class AscendConv3dLayer(nn.Conv3d):
    def forward_oot(self,x):
        return torch.nn.functional.conv3d(x,self.weight,self.bias,stride=self.stride,
            padding=self.padding,dilation=self.dilation,groups=self.groups)
    def forward(self,x):return self._forward_method(x)

class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed=nn.Module()
        m=AscendConv3dLayer(3,1152,(2,16,16),stride=(2,16,16))
        m._forward_method=m.forward_oot
        self.patch_embed.proj=m
    def forward(self,x):
        y=self.patch_embed.proj(x).view(x.shape[0],-1)
        return y+torch.ones_like(y)

class Trial(unittest.TestCase):
    def test_profile(self):
        name,f,pin=build('q4','qvision-test')
        c=json.loads(f['launch.json'])
        self.assertNotIn('--language-model-only',c)
        self.assertEqual(json.loads(c[c.index('--limit-mm-per-prompt')+1]),dict(image=1,video=0))
        self.assertEqual(c[c.index('--mm-processor-cache-gb')+1],'0')
        self.assertEqual(json.loads(f['qkv-site.json'])['rows'],[16,17,32])
        self.assertIn(b'/v1/chat/completions',f['run_window.py'])
    def test_operands(self):
        x=torch.linspace(-2,2,1536).reshape(1,3,2,16,16).bfloat16()
        w=x.clone()
        b=torch.tensor([.21]).bfloat16()
        with self.assertRaises(AssertionError):operands(32,x[...,1:],w,b)
        with self.assertRaises(AssertionError):operands(31,x,w,b)
        pad,v,c=operands(17,x,w,b)
        self.assertEqual(tuple(pad.shape),(1,3,2,31,31))
        self.assertTrue(torch.equal(pad[...,15:,15:],x))
        self.assertEqual(pad[...,:15,:].count_nonzero(),0)
        self.assertEqual(pad[...,:,:15].count_nonzero(),0)
        low,v,c=operands(32,x,w,b)
        self.assertIs(v,w)
        self.assertIs(c,b)
        self.assertFalse(torch.equal(low,x))
        self.assertEqual(low.dtype,x.dtype)
        with self.assertRaises(AssertionError):operands(32,x*999,w,b)
    @torch.inference_mode()
    def test_consumption(self):
        env={}
        extract('routing_probe.py','class Pins','def install',env)
        torch.manual_seed(6)
        model=nn.Module()
        model.visual=Vision().eval().bfloat16()
        m=model.visual.patch_embed.proj
        x=torch.randn(2,3,2,16,16).bfloat16()
        control=model.visual(x)
        for mode in [16,17,32]:
            for live in [False,True]:
                ev=dict(calls=0,writes=0,reads=0,changed=0,steps=[])
                pins=env['Pins']()
                try:
                    install(model,ev,pins,mode,live)
                    out=model.visual(x)
                finally:pins.remove()
                self.assertEqual([ev['reads'],ev['calls'],ev['writes']],[1,1,int(live)])
                self.assertEqual(ev['steps'][0]['sum'],digest(out))
                self.assertEqual(torch.equal(out,control),not live)
                self.assertTrue(torch.equal(model.visual(x),control))
        m._forward_method=m.forward
        with self.assertRaises(AssertionError):install(model,{},pins,16,True)
