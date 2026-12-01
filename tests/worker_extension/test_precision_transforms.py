import unittest
import torch
from fault_injection.engines.precision_transforms import cast_roundtrip,symmetric_precision,conv_operands
from fault_injection.engines.region_lease import RegionLeases,exact
from fault_injection.sites.conv_precision import ConvPrecisionSite
from types import SimpleNamespace as NS


class Precision(unittest.TestCase):
    def test_fp16_roundtrip_uses_real_dtype_range_and_keeps_original(self):
        x=torch.tensor([1.0001,1e-9,70000.],dtype=torch.float32);before=x.clone()
        y=cast_roundtrip(x,torch.float16)
        self.assertTrue(torch.equal(x,before));self.assertEqual(y.dtype,x.dtype)
        self.assertEqual(y[0].item(),1.);self.assertEqual(y[1].item(),0.);self.assertTrue(torch.isposinf(y[2]))

    def test_symmetric_bits_scalar_reference_including_zero(self):
        for bits in (2,4,8):
            x=torch.tensor([-3.,-1.3,0.,1.7,3.]);bound=2**(bits-1)-1;s=3./bound
            expected=torch.tensor([max(-bound,min(bound,round(float(t)/s)))*s for t in x])
            torch.testing.assert_close(symmetric_precision(x,bits),expected,rtol=1e-6,atol=1e-6)
            self.assertTrue(torch.equal(symmetric_precision(torch.zeros(4),bits),torch.zeros(4)))

    def test_real_conv_geometry_and_readonly_arguments_preserved(self):
        gen=torch.Generator().manual_seed(16)
        x=torch.randn((1,2,4,4,4),generator=gen);w=torch.randn((3,2,2,2,2),generator=gen);b=torch.randn(3,generator=gen)
        values=dict(input=x,weight=w,bias=b,stride=[2,2,2],padding=[0,0,0],dilation=[1,1,1],groups=1)
        saved=[t.clone() for t in (x,w,b)]
        for variant,bits in [('compute_fp16',None),('precision_bits',4)]:
            changed=conv_operands(values,variant=variant,bits=bits)
            for k in ('stride','padding','dilation','groups'):self.assertEqual(changed[k],values[k])
            out=torch.ops.aten.conv3d.default(**changed).to(x.dtype)
            self.assertEqual(out.shape,(1,3,2,2,2))
            self.assertTrue(all(torch.equal(a,c) for a,c in zip(saved,(x,w,b))))
            if variant=='precision_bits':self.assertIs(changed['bias'],b)

    def test_invalid_precision_declines_instead_of_substitution(self):
        for bits in (0,3,16,True):
            with self.assertRaises(ValueError):symmetric_precision(torch.ones(2),bits)
        with self.assertRaises(ValueError):cast_roundtrip(torch.ones(2),torch.int8)
        with self.assertRaises(ValueError):conv_operands({},variant='fp8_e4m3')

    def test_site_uses_actual_conv_and_restores_before_next_forward(self):
        class Visual(torch.nn.Module):
            def __init__(self):
                super().__init__();self.patch_embed=torch.nn.Module()
                self.patch_embed.proj=torch.nn.Conv3d(2,3,2,bias=True).to(torch.bfloat16)
            def forward(self,x):return self.patch_embed.proj(x).flatten(1)+1
        torch.manual_seed(16)
        for variant,bits in [('compute_fp16',None),('precision_bits',4)]:
            with self.subTest(variant=variant),torch.inference_mode():
                model=torch.nn.Module();model.visual=Visual()
                x=torch.randn(1,2,4,4,4,dtype=torch.bfloat16);original=x.clone()
                weights=[p.clone() for p in model.parameters()]
                normal=model.visual(x)
                leases=RegionLeases('vision',1,stream=lambda:0,complete=lambda s:None)
                site=ConvPrecisionSite(model,NS(input_batch=NS(req_ids=['image-r'])),fault=True,region_leases=leases,variant=variant,bits=bits)
                site.install();out=model.visual(x);site.finish_forward();site.close()
                self.assertEqual(len(site.events),1)
                event=site.events[0]
                self.assertTrue(event['actual_conv_recomputed'] and event['original_geometry_preserved'])
                self.assertTrue(event['applied'] and event['consumed'] and event['restored'])
                self.assertTrue(exact(x,original));self.assertEqual(leases.count(),0)
                self.assertTrue(all(exact(a,b) for a,b in zip(weights,model.parameters())))
                self.assertTrue(exact(model.visual(x),normal))


if __name__=='__main__':unittest.main()
