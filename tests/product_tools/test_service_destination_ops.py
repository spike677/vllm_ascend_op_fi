"""CPU controls for the raw-attention to private HC argument variant."""
import unittest

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_destination_ops import capture


class Destination(unittest.TestCase):
    def setUp(self):
        self.spans=(Span("first",0,1),Span("second",1,3))

    def test_each_row_stays_with_its_owner_across_channels_and_tp(self):
        for width,channels,heads,dim,take,flat in (
                (2048,4,8,256,8,True),(2048,4,2,256,2,True),
                (5120,4,32,512,10,False),(5120,4,8,512,8,False)):
            original=torch.arange(1,1+3*heads,dtype=torch.bfloat16).reshape(3,heads,1).repeat(1,1,dim)
            source=original.clone()
            r=torch.full((3,channels,width),-0.,dtype=torch.bfloat16)
            normal=r.clone()
            saved=capture(source,self.spans,channels=channels,width=width,heads=heads,head_dim=dim)
            source.mul_(0)   # simulate a subsequent in-place gate on the normal path
            operand,m=saved.operand(r.flatten(1) if flat else r,self.spans,channel=0,sample=True)
            self.assertNotEqual(operand.data_ptr(),r.data_ptr())
            expected=normal.clone()
            for i in range(3):
                for h in range(take):
                    expected[i,0,h*dim:(h+1)*dim]=i*heads+h+1
            self.assertTrue(torch.equal(expected.view(torch.int16),operand.view_as(r).view(torch.int16)))
            self.assertTrue(torch.equal(r.view(torch.int16),normal.view(torch.int16)))
            self.assertEqual(m["by_span"],[take*dim,2*take*dim])
            self.assertEqual(m["untouched"],3*(channels*width-take*dim))
            self.assertFalse(m["producer_pointer_changed"] or m["original_written"])
            with self.assertRaisesRegex(ValueError,"REUSED"):
                saved.operand(r,self.spans,channel=0)

    def test_contract_and_display_match_the_private_boundary(self):
        from dataclasses import replace
        from fault_injection.b3.service_catalogue import CONTRACTS,DESTINATION_NAME,RANGE_NAME,describe
        from dcatpfi_tools.b3_display import location
        spec=CONTRACTS[DESTINATION_NAME]
        self.assertRaises(ValueError,replace,spec,gain=2)
        for model,consumer in [('q4','mlp_hyper_connection.combine_and_mix'),('v41','npu_hc_post.residual')]:
            row=describe(DESTINATION_NAME,model,'layers.0.self_attn')
            self.assertEqual(row['handler'],'attention_residual')
            self.assertEqual(row['consumer'],consumer)
            self.assertEqual(row['kind'],'transient')
            self.assertIn('私有残差',row['relation'])
            self.assertIn('残差实参',location(row,[]))
            self.assertIn('矩阵乘操作数',location(describe(RANGE_NAME,model),[]))

    def test_tp8_head_order_and_missing_rank(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from fault_injection.b3.service_destination_group import partition, validate_group
        spec=SimpleNamespace(mode='attention_residual',gain=1,
             role=SimpleNamespace(reader=lambda model:'hc_post',key='residual_destination'))
        members=[1,3,5,7,0,2,4,6]
        dispatch=dict(model='v41',group=members,heads=64,head_dim=512,width=5120,
                      channels=4,channel=0,unsharded_tokens=True,consumer='hc_post',
                      stage='before_inverse_rope',sources={'model':'source'})
        sites=[dict(site='model.layers.0.self_attn',method='V41Destination',
                    role=spec.role.key,dispatch=dispatch,operands=dict(heads=8,head_dim=512),
                    ownership=partition(members,r,64,512,5120)) for r in members]
        validate_group(sites,members,spec)
        self.assertEqual(sites[4]['ownership']['local_heads'],[32,40])
        self.assertEqual(sites[4]['ownership']['columns'],4096)
        self.assertTrue(sites[4]['ownership']['complete'])
        small=partition([0,1],1,64,512,5120)
        self.assertEqual(small['source_heads'],[32,42])
        self.assertFalse(small['complete'])
        bad=deepcopy(sites)
        bad[3]['ownership']['source_heads']=[0,8]
        for rows in (sites[:-1],sites[::-1],bad):
            with self.assertRaises(ValueError):
                validate_group(rows,members,spec)
        for patch in (dict(unsharded_tokens=False),dict(channel=1),dict(heads=32),
                      dict(group=members[::-1]),dict(stage='post_project')):
            with self.assertRaises(ValueError):
                validate_group([dict(s,dispatch=dict(dispatch,**patch)) for s in sites],members,spec)

    def test_flat_prefix_would_cross_requests(self):
        src=torch.tensor([1,2,3],dtype=torch.bfloat16).reshape(3,1,1)
        r=torch.zeros((3,4,1),dtype=torch.bfloat16)
        bad=r.clone()
        bad.view(-1)[:3]=src.flatten()
        got,_=capture(src,self.spans,channels=4,width=1,heads=1,head_dim=1).operand(
            r,self.spans,channel=2)
        self.assertEqual(bad[0,:,0].tolist(),[1.,2.,3.,0.])
        self.assertEqual(got[:,:,0].tolist(),[[0.,0.,v,0.] for v in (1.,2.,3.)])
        self.assertFalse(torch.equal(got,bad))

    def test_unproven_axis_shape_and_padding_refused(self):
        src=torch.zeros(3,2,4,dtype=torch.bfloat16)
        r=torch.zeros(3,4,6,dtype=torch.bfloat16)
        def save(s=src,t=self.spans):
            return capture(s,t,channels=4,width=6,heads=2,head_dim=4)
        for spans in ((Span("x",0,1),Span("y",2,3)),(Span("x",0,2),Span("x",2,3))):
            with self.assertRaises(ValueError):
                save(t=spans)
        for source in (src.float(),src[:2],src.view(3,4,2),src+float("nan")):
            with self.assertRaises(ValueError):
                save(source)
        for arg,spans,ch in ((r,self.spans[::-1],0),(r,self.spans,4),(r[:1],self.spans,0),
                             (r.float(),self.spans,0),(r.transpose(1,2),self.spans,0)):
            with self.assertRaises(ValueError):
                save().operand(arg,spans,channel=ch)
        _,unchanged=save().operand(r,self.spans,channel=0)
        self.assertEqual(unchanged["changed"],0)
