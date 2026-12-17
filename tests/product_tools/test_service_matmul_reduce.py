"""Verify reduction and consumer identities using real CPU dispatch boundaries."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase

import torch

from fault_injection.b3.service_matmul_call import OperandCall,reference
from fault_injection.b3.service_matmul_reduce import ReduceRead, HCRead
from fault_injection.b3.service_matmul_site import validate_group, ownership, SOURCES, LINEAR_OP, REDUCE, POST
from fault_injection.b3.service_matmul_v41 import schema, valid_rows
from fault_injection.b3.service_catalogue import RANGE_NAME, CONTRACTS
from test_service_matmul_linear import unquantized_stub


_LIB = torch.library.Library('dcat_range_test','FRAGMENT')
_LIB.define('join(Tensor x, str group_name) -> Tensor')
_LIB.impl('join', lambda x, group_name: x + 3, 'CPU')
_LIB.define('local(Tensor(a!) x, str group_name) -> Tensor(a!)')
_LIB.impl('local', lambda x, group_name: x.fill_(3), 'CPU')


def sites(size):
    members=list(range(1,2*size,2))
    k=8192//size
    d=dict(group=members,consumer='wo_b.all_reduce',heads=64,operator=LINEAR_OP,reduction=REDUCE,
           post=POST,storage_format=2,pattern='half',sources=SOURCES,exponent=reference(k,1).exponent,
           hidden=5120,local_k=k,global_k=8192,groups=8,o_rank=1024,weight_backing=5120*k*2)
    return [dict(site='language_model.model.layers.0.self_attn.wo_b',replica=None,
                 role='matmul_inputs', method='V41Range',dispatch=d,
                 ownership=ownership(members,i,k,64),operands=dict(weight=dict(
                     shape=[5120,k],stride=[k,1],dtype='torch.bfloat16')))
            for i in range(size)],members


class Reduce(TestCase):
    def test_members(self):
        for size in (2,8):
            sites_,members=sites(size)
            validate_group(sites_,members,CONTRACTS[RANGE_NAME])
            self.assertEqual(sites_[0]['dispatch']['exponent'],60 if size==8 else 59)
            for bad in ('member','shape','wrong_reader','missing','mixed'):
                revised=deepcopy(sites_)
                if bad=='member':
                    revised[1]['ownership']=deepcopy(revised[0]['ownership'])
                if bad=='shape':
                    revised[1]['operands']['weight']['shape'][1]//=2
                if bad=='wrong_reader':
                    revised[1]['dispatch']=dict(revised[1]['dispatch'],reduction='reduce_scatter')
                if bad=='missing':
                    revised.pop()
                if bad=='mixed':
                    revised[-1]['method']='Q4Range'
                with self.assertRaises(ValueError):
                    validate_group(revised,members,CONTRACTS[RANGE_NAME])

    def test_valid_rows(self):
        frame=({'request_ids':['a','b'],'status':'OBSERVED','token_row_status':'OBSERVED',
                'token_row_ranges':{'a':[0,1],'b':[1,4]}},{'b':3,'a':1})
        x=torch.ones((4,4),dtype=torch.bfloat16)
        meta=NS(swa=NS(num_actual_tokens=4))
        self.assertEqual(valid_rows(frame,meta,x,x,x)[1],4)
        for i in range(3):
            args=[x,x,x]
            args[i]=x[:3]
            with self.assertRaises(ValueError):
                valid_rows(frame,meta,*args)

    @torch.inference_mode()
    def trial(self, *, fault=None, inplace=False):
        x=torch.ones((2,512),dtype=torch.bfloat16)
        w=torch.ones((4,512),dtype=x.dtype)
        op=unquantized_stub()
        schema(op)
        out=torch.empty((2,4),dtype=x.dtype)
        comm=(torch.ops.dcat_range_test.local if inplace else torch.ops.dcat_range_test.join).default
        trace=ReduceRead(out,'TP:4',reduce_op=comm,sample=True)
        with trace:
            trace.call=OperandCall(x,w,op=op,gain=1,valid=(0,1),fmt=lambda t:2,free=lambda:4<<30)
            with trace.call:
                a=op(x,w)
            initial=a.clone()
            result=comm(a.clone() if fault=='alias' else a, 'DP:4' if fault=='group' else 'TP:4')
            if fault=='double':
                comm(a,'TP:4')
            if fault=='mutate':
                result.fill_(0)
            out.copy_(result.clone() if fault=='copy' else result)
        if fault=='reader':
            out.zero_()
        facts=trace.received(out)
        self.assertTrue(torch.equal(x,torch.ones_like(x)) and torch.equal(w,torch.ones_like(w)))
        self.assertEqual(facts['received_sha256'],facts['reduced_sha256'])
        self.assertEqual(facts['in_place'],inplace)
        if inplace:
            self.assertEqual(facts['received']['finite_nonzero'],out.numel())
            self.assertNotEqual(facts['local_sha256'],facts['received_sha256'])
            self.assertFalse(torch.equal(initial.view(torch.int16),a.view(torch.int16)))

    def test_join(self):
        for inplace in (False,True):
            self.trial(inplace=inplace)
            for fault in ('alias','group','copy','reader','double','mutate'):
                with self.subTest(inplace=inplace,fault=fault),self.assertRaises(ValueError):
                    self.trial(fault=fault,inplace=inplace)

    def test_signed_columns(self):
        import base64, zlib, hashlib
        from fault_injection.b3.service_matmul_reduce import column_proof
        x=torch.tensor([[0,float('inf'),float('-inf'),float('nan')]],dtype=torch.bfloat16)
        proof=column_proof(x.repeat(2,1))
        self.assertTrue(proof['uniform'])
        self.assertEqual(zlib.decompress(base64.b64decode(proof['values'])),bytes(range(4)))
        self.assertEqual(proof['sha256'],hashlib.sha256(bytes(range(4))*2).hexdigest())
        other=column_proof(torch.cat([x,x.flip(1)]))
        self.assertFalse(other['uniform'])
        self.assertNotEqual(proof['sha256'],other['sha256'])

    def test_post_mutation(self):
        x=torch.ones((3,2),dtype=torch.bfloat16)
        with HCRead(torch.ops.aten.relu.default,x) as tap:
            x.zero_()
            y=torch.relu(x.unsqueeze(0)).squeeze(0)
        with self.assertRaises(ValueError):
            tap.verify(y)

    def test_post(self):
        x=torch.ones((3,2),dtype=torch.bfloat16)
        for actual in (True,False):
            with HCRead(torch.ops.aten.relu.default,x) as tap:
                y=torch.relu((x if actual else x.clone()).unsqueeze(0)).squeeze(0)
            if actual:
                tap.verify(y)
                with self.assertRaises(ValueError):
                    tap.verify(y.clone())
            else:
                with self.assertRaises(ValueError):
                    tap.verify(y)
