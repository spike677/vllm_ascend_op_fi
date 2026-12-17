import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from fault_injection.b3.service_visual import Q4Visual,V41Visual


class Conv(nn.Conv3d):
    def forward(self,x):
        return F.conv3d(x,self.weight,self.bias,stride=self.stride,padding=self.padding,
                        dilation=self.dilation,groups=self.groups)


class Tower(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.linear = linear
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Linear(6,4) if linear else Conv(1,4,(2,16,16),stride=(2,16,16))
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].norm1 = nn.RMSNorm(4)
        self.clone_result = False

    def prepare_encoder_metadata(self,grid):
        return dict(pos_embeds=torch.ones(sum(g[1]*g[2] for g in grid),4))

    def forward(self,x,grid_thw,w=None,encoder_metadata=None):
        y = self.patch_embed.proj(x).view(len(x),4)
        if self.clone_result:
            y = y.clone()
        if self.linear:
            return self.blocks[0].norm1(y)
        meta = encoder_metadata or self.prepare_encoder_metadata(grid_thw)
        return y + meta['pos_embeds']


class Root(nn.Module):
    def __init__(self,linear):
        super().__init__()
        if linear:
            self.vision = Tower(True)
        else:
            self.visual = Tower(False)

    def _process_image_input(self,x,grid,**kw):
        if x is None:
            return None
        if hasattr(self,'visual'):
            return self.visual(x,grid,**kw)
        return [self.vision(part,h,w) for part,(h,w) in zip(x,grid,strict=True)]


class VisualBinding(unittest.TestCase):
    def make(self,cls=Q4Visual,measure=True,mode='image_previous',gain=1):
        root = Root(cls is V41Visual).eval()
        target = (root.visual if cls is Q4Visual else root.vision).patch_embed.proj
        role = SimpleNamespace(key='patch',reader=lambda m:m)
        spec = SimpleNamespace(mode=mode,gain=gain,role=role)
        obj = cls(SimpleNamespace(model=root),target,None,spec,measure=measure)
        obj.attach()
        return root,obj

    def setUp(self):
        self.x = torch.arange(4*512).reshape(4,1,2,16,16).float()/256
        self.grid = [[1,1,2],[1,1,2]]

    @torch.inference_mode()
    def test_q4_only_image_forward_consumes_live_position(self):
        m,a = self.make()
        before = a.operands(a.module)
        direct = m.visual(self.x,self.grid)
        expected = m.visual(self.x[[0,0,2,2]],self.grid)
        self.assertEqual(a.report()['steps'],0)
        self.assertFalse(torch.equal(expected,direct))
        self.assertIsNone(m._process_image_input(None,None))
        self.assertTrue(torch.equal(m._process_image_input(self.x,self.grid),expected))
        meta = m.visual.prepare_encoder_metadata(self.grid)
        self.assertTrue(torch.equal(m._process_image_input(self.x,self.grid,encoder_metadata=meta),expected))
        self.assertEqual(a.report()['attempts']['hits'],2)
        self.assertEqual(a.report()['readers'],4)
        self.assertEqual(a.report()['visual']['bypassed_image_encoder'],1)
        self.assertTrue(a.bound())
        a.detach()
        self.assertTrue(a.report()['idle'])
        self.assertEqual(before,a.operands(a.module))
        self.assertTrue(torch.equal(m._process_image_input(self.x,self.grid),direct))

    @torch.inference_mode()
    def test_conv_variants_are_transient(self):
        for mode,gain in [('patch_input_e4m3fn',3),('patch_asymmetric',15),('patch_truncate_fp16',10)]:
            m,a = self.make(mode=mode,gain=gain,measure=False)
            y = m.visual(self.x,self.grid)
            self.assertFalse(torch.equal(m._process_image_input(self.x,self.grid),y))
            self.assertEqual(a.report()['attempts']['hits'],1)
            self.assertFalse(a.report()['examples'])
            a.detach()
            self.assertTrue(torch.equal(m._process_image_input(self.x,self.grid),y))

    @torch.inference_mode()
    def test_v41_multiple_tiles(self):
        m,a = self.make(V41Visual)
        x = torch.arange(24).reshape(4,6).float()
        grid = [[1,1],[1,3]]
        single,rest = m._process_image_input([x[:1],x[1:]],grid)
        self.assertEqual(a.report()['steps'],2)
        self.assertEqual(a.report()['attempts']['hits'],1)
        self.assertEqual(a.report()['skipped'],dict(NO_PREVIOUS_PATCH=1))
        self.assertEqual(a.report()['visual']['pairs'],1)
        a.detach()
        ref = m._process_image_input([x[:1],x[[1,2,2]]],grid)
        self.assertTrue(torch.equal(single,ref[0]) and torch.equal(rest,ref[1]))

    @torch.inference_mode()
    def test_linear_cast_is_not_a_convolution(self):
        m,a = self.make(V41Visual,mode='patch_input_e4m3fn',gain=3)
        x = torch.arange(24).reshape(4,6).float()/7
        out = m._process_image_input([x],[[2,2]])
        self.assertEqual(a.report()['attempts']['hits'],1)
        read = a.report()['examples']['1-single']['read']
        self.assertEqual(read['reader'],'blocks.0.norm1')
        self.assertEqual(read['applied'],[4,6])
        self.assertEqual(read['before'][1:],read['actual'][1:])
        a.detach()
        ref = m._process_image_input([x.to(torch.float8_e4m3fn).float()],[[2,2]])
        self.assertTrue(torch.equal(out[0],ref[0]))

    @torch.inference_mode()
    def test_copy_is_not_a_bound_reader(self):
        m,a = self.make()
        m.visual.clone_result = True
        with self.assertRaisesRegex(ValueError,'PATCH_READER_MISSING'):
            m._process_image_input(self.x,self.grid)
        self.assertEqual(a.report()['attempts']['failed'],1)
        self.assertEqual(a.report()['attempts']['hits'],0)
        a.detach()
        self.assertTrue(a.report()['idle'])
