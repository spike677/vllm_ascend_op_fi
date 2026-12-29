import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.engines.approved_quant_variants import (
    faulty_requant_half, act_fn_output_fp16_round, conv3d_input_e4m3range_fakequant)
from fault_injection.engines.precision_transforms import conv_operands
from fault_injection.engines.region_lease import RegionLeases, exact
from fault_injection.sites.approved_quant import ApprovedQuantSite


class ApprovedMath(unittest.TestCase):
    def test_row11_order_scalar_reference_and_zero(self):
        x=torch.tensor([[1.25,-4.5,10.0],[0,0,0]],dtype=torch.bfloat16)
        result=faulty_requant_half(x)
        expected=[]
        for row in x.tolist():
            y=[v*.5 for v in row];s=max(max(abs(v) for v in y)/127,1e-12)
            expected.append([max(-127,min(127,round(v/s)))*s for v in y])
        self.assertTrue(exact(result,torch.tensor(expected,dtype=x.dtype)))

    def test_row3_real_fp16_range(self):
        x=torch.tensor([1.0,70000.],dtype=torch.bfloat16)
        result=act_fn_output_fp16_round(x)
        self.assertTrue(torch.isposinf(result[1]));self.assertTrue(torch.isfinite(x).all())

    def test_row32_uniform448_input_only_actual_conv(self):
        x=torch.linspace(-4,4,64).reshape(1,1,4,4,4).to(torch.bfloat16)
        w=torch.ones(1,1,2,2,2,dtype=x.dtype);b=torch.ones(1,dtype=x.dtype)
        values=dict(input=x,weight=w,bias=b,stride=[1,1,1],padding=[0,0,0],dilation=[1,1,1],groups=1)
        changed=conv_operands(values,variant='input_e4m3range')
        expected=torch.tensor([round(v/(4/448))*(4/448) for v in x.flatten().tolist()],dtype=x.dtype).reshape(x.shape)
        self.assertTrue(exact(changed['input'],expected));self.assertIs(changed['weight'],w);self.assertIs(changed['bias'],b)
        out=torch.ops.aten.conv3d.default(**changed)
        self.assertEqual(out.shape,(1,1,3,3,3))
        self.assertTrue(exact(conv3d_input_e4m3range_fakequant(torch.zeros_like(x)),torch.zeros_like(x)))


class ActualOperandChain(unittest.TestCase):
    def test_device_candidate_disagreement_never_reaches_consumer(self):
        from fault_injection.sites import approved_quant
        x=torch.tensor([[1.0,3.0,-2.0]],dtype=torch.bfloat16)
        reference=faulty_requant_half(x)
        leases=RegionLeases('owner',1,stream=lambda:'s',complete=lambda s:None)
        site=ApprovedQuantSite(None,None,fault=True,region_leases=leases,variant='faulty_requant_half')
        with patch.object(approved_quant.math,'faulty_requant_half',side_effect=[reference+1,reference]):
            private=site.leased_input('real.projection',x)
        self.assertTrue(exact(private,reference))
        joined=site.inputs[id(private)]
        self.assertEqual(joined['arithmetic']['npu_candidate_changed_elements'],3)
        self.assertEqual(joined['arithmetic']['execution'],'torch_cpu_reference_to_original_device')
        leases.consumed(joined['token']);leases.complete('s');leases.restore(joined['token'])
        self.assertTrue(exact(private,x));self.assertEqual(leases.count(),0)

    def test_each_private_operand_consumed_and_exactly_restored(self):
        for variant in ('act_fn_output_mantissa3_round','act_fn_output_fp16_round','faulty_requant_half','qmm_pertoken_scale_gain'):
            with self.subTest(variant=variant),patch.object(torch,'npu',NS(current_stream=lambda:'s'),create=True):
                complete=[];leases=RegionLeases('owner',1,stream=lambda:'s',complete=complete.append)
                site=ApprovedQuantSite(None,NS(input_batch=NS(req_ids=['real'])),fault=True,region_leases=leases,variant=variant)
                site.actual_rows=lambda:2;site.forward_calls=[{}]
                x=torch.tensor([[.123,2.,-3.],[.5,.75,1.]],dtype=torch.bfloat16);saved=x.clone()
                seen=[]
                def quant(v):
                    s=(v.float().abs().amax(-1)/127).clamp_min(1e-12)
                    return torch.round(v.float()/s[:,None]).clamp(-127,127).to(torch.int8),s
                def qmm(q,w,ws,**kw):
                    seen.append((q.clone(),kw['pertoken_scale'].clone()))
                    return ((q.float()@w.float())*kw['pertoken_scale'][:,None]*ws).to(torch.bfloat16)
                site.real_quant=quant;site.real_qmm=qmm
                actual=site.leased_input('mlp.act_fn',x) if variant.startswith('act_fn_output_') else site.prepare_input('proj',None,x)
                q,scale=quant(actual);qs=q.clone();ss=scale.clone()
                c=dict(x=actual,quant=(q,scale),stream='s',name='proj')
                output=site.qmm(c,q,torch.ones(3,2,dtype=torch.int8),torch.ones(2),dict(pertoken_scale=scale,output_dtype=torch.bfloat16))
                event=site.events[0]
                self.assertTrue(event['consumed'] and event['restored']);self.assertFalse(event['failed'])
                self.assertTrue(exact(x,saved));self.assertTrue(exact(q,qs));self.assertTrue(exact(scale,ss))
                self.assertEqual(leases.count(),0);self.assertFalse(site.inputs);self.assertTrue(complete)
                self.assertEqual(output.shape,(2,2))
                if variant=='qmm_pertoken_scale_gain':
                    self.assertTrue(exact(seen[-1][0],qs));self.assertTrue(exact(seen[-1][1],ss*2))

    def test_padded_request_refused_keeps_lease_for_recovery(self):
        with patch.object(torch,'npu',NS(current_stream=lambda:'s'),create=True):
            leases=RegionLeases('owner',1,stream=lambda:'s',complete=lambda s:None)
            site=ApprovedQuantSite(None,None,fault=True,region_leases=leases,variant='faulty_requant_half')
            x=site.prepare_input('p',None,torch.ones(2,3,dtype=torch.bfloat16));site.actual_rows=lambda:1
            q=torch.ones(2,3,dtype=torch.int8);scale=torch.ones(2)
            with self.assertRaisesRegex(RuntimeError,'ACTUAL_ROWS_UNPROVEN'):
                site.qmm(dict(x=x,quant=(q,scale),stream='s'),q,q,scale,dict(pertoken_scale=scale))
            self.assertEqual(leases.count(),1)
