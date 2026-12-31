"""No device initialization, no remote dependencies, no inferred hardware pass."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_scale_history as history
from fault_injection.b3.bindings import a5_float as fp, a5_projection as projection
from fault_injection.b3.bindings import a5_comm, a5_cache, a5_device, guards, combine
from fault_injection.b3.bindings.interfaces import device_method
from fault_injection.b3.service_projection import Projection
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_catalogue import CONTRACTS, ROLES, OVERFLOW_NAME
from fault_injection.b3.bindings.registry import FLOAT_FORMATS, REGISTRY


def device_probe(x, y=None):
    return torch.sigmoid(x)


class A5(unittest.TestCase):
    def setUp(self):
        self.spans=(Span("red",0,2), Span("blue",2,4))
        self.x=torch.linspace(-7,5,5*128).view(5,128).bfloat16()

    def test_device_fields(self):
        self.assertEqual(device_method(device_probe,'A',(('A','x y','sigmoid',1),)),'device_probe')
        for edge in (('B','x y','sigmoid',1),('A','x z','sigmoid',1),('A','x y','tanh',1)):
            with self.assertRaisesRegex(ValueError,'DEVICE_EDGE'):
                device_method(device_probe,'A',(edge,))
        self.assertGreaterEqual(len(a5_device.METHODS),57)
        self.assertTrue(any(len(v)>1 for v in a5_device.METHODS.values()))
        self.assertEqual(len(ROLES),18)
        self.assertTrue(set(FLOAT_FORMATS.values()) <=
                        {n for edge in REGISTRY if edge.role=='projection' for n in edge.names})

    def test_fp4_codes(self):
        packed=torch.arange(256,dtype=torch.uint8).view(2,128)
        self.assertTrue(torch.equal(fp.encode(fp.decode(packed,True),True),packed))
        v=torch.tensor([.25,.75,1.25,1.75,-.25,-.75,-1.25,-1.75])
        self.assertEqual(fp.decode(fp.encode(v,True),True).tolist(),[0,1,1,2,0,-1,-1,-2])
        self.assertEqual(fp.decode(fp.encode(v,True,True),True).tolist(),[0,.5,1,1.5,-.5,-1,-1.5,-2])
        with self.assertRaises(ValueError):
            fp.encode(v[:1],True)

    def test_fp8_floor(self):
        v=torch.linspace(-448,448,2049)
        a=fp.decode(fp.encode(v,floor=True))
        self.assertTrue(bool((a<=v).all()))
        self.assertTrue(torch.equal(fp.decode(fp.encode(a)),a))
        self.assertEqual(fp.decode(fp.encode(v*2))[[0,-1]].tolist(),[-448.,448.])
        with self.assertRaises(ValueError):
            fp.decode(torch.tensor([127],dtype=torch.uint8))

    def test_exponents(self):
        codes=torch.arange(1,255,dtype=torch.uint8)
        self.assertTrue(torch.equal(fp.store_scale(fp.scales(codes),codes),codes))
        self.assertEqual(fp.scales(torch.tensor([126,127,128],dtype=torch.uint8)).tolist(),[.5,1.,2.])
        for value in (torch.tensor([255],dtype=torch.uint8),torch.zeros(1),torch.tensor([torch.inf])):
            with self.assertRaises(ValueError):
                fp.scales(value)

    def test_dynamic_packets(self):
        modes=set()
        for fp4,block in ((True,32),(False,32),(False,128),(False,None)):
            q=fp.encode(self.x,fp4)
            s=torch.full((5,2,2),127,dtype=torch.uint8) if block==32 else torch.ones(5)
            for rule in CONTRACTS.values():
                if rule.role.key!='projection' or rule.mode in ('weight','weight_scale','expert_code_lsb'):
                    continue
                if rule.mode in ('early_dequant','input_fp16_cast','fused_cast_boundary'):
                    with self.assertRaisesRegex(ValueError,'A5_MODE'):
                        fp.activation(q,s,self.x,self.spans,rule,fp4=fp4,block=block)
                    continue
                modes.add(rule.mode)
                a,b,count=fp.activation(q,s,self.x,self.spans,rule,fp4=fp4,block=block,
                                         previous=torch.full((4,4 if block==32 else 1),.5))
                self.assertTrue(torch.equal(fp.raw(a)[4],fp.raw(q)[4]))
                self.assertTrue(torch.equal(b[4],s[4]))
                if rule.mode=='previous':
                    self.assertTrue(torch.equal(fp.raw(a)[[1,3]],fp.raw(q)[[0,2]]))
                if rule.mode=='transfer':
                    self.assertTrue(torch.equal(fp.raw(a),fp.raw(q)))
                    self.assertTrue(bool((fp.scales(b[:4])==1/256).all()))
            self.assertTrue(torch.equal(fp.raw(q),fp.raw(fp.encode(self.x,fp4))))
        self.assertEqual(len(modes),8)

    def test_vector_history(self):
        s=torch.arange(1,21,dtype=torch.float32).view(5,4)
        prev={'red':(torch.tensor([4]),s[4:])}
        a=history.predecessor(s,torch.tensor([5,6,0,1]),self.spans,prev,vector=True)
        self.assertTrue(torch.equal(a.operand,s[[4,0,2,2,4]]))
        self.assertEqual(a.counts['cross_step'],1)
        with self.assertRaises(ValueError):
            history.predecessor(s,torch.tensor([5,6,0,1]),self.spans,prev)

    def test_lease(self):
        obj=type('AscendW4A4MXFP4DynamicLinearMethod',(),{})()
        s=torch.full((128,2,2),124,dtype=torch.uint8).transpose(0,1)
        w=fp.encode(self.x,True).T
        layer=NS(weight=w,quant_method=obj,weight_scale=s,
                 _mxfp8_scale_buf=s.contiguous(),weight_scale_fp32=fp.scales(s).transpose(0,1).flatten(1))
        for key,gain,n in [('weight',96,1),('weight_scale',64,3)]:
            lease=projection.FloatLease(layer,Projection(key,gain))
            values=lease.operands()
            self.assertEqual(len(values),n)
            before={k:(v.data_ptr(),fp.raw(v).clone()) for k,v in values.items()}
            lease.prepare()
            lease.install()
            self.assertTrue(all(k>0 for k in lease.changed))
            lease.restore()
            for k,t in values.items():
                self.assertEqual(t.data_ptr(),before[k][0])
                self.assertTrue(torch.equal(fp.raw(t),before[k][1]))
            self.assertTrue(all(r['before_sha256']==r['restored_sha256'] for r in lease.restored))

    def test_scale_alias_and_drift(self):
        v=torch.full((1,128,2),127,dtype=torch.uint8)
        m=NS(weight_scale=v,_mxfp8_scale_buf=v.view_as(v),weight_scale_fp32=torch.ones_like(v,dtype=torch.float32))
        lease=projection.FloatLease(m,Projection('weight_scale',64))
        self.assertEqual(len(lease.operands()),2)
        lease.prepare()
        m.weight_scale_fp32[0,3,0]=2
        with self.assertRaisesRegex(ValueError,'DRIFT'):
            lease.install()
        self.assertFalse(lease.changes)

    def test_cache(self):
        cache=torch.zeros(4,128,1,544,dtype=torch.uint8)
        rows=a5_cache.plane(cache)[2,1:4,0]
        data=torch.linspace(-5,5,3*512).view(3,512)
        rows[:,:512]=fp.raw(fp.encode(data))
        rows[:,512:]=torch.ones(3,16,dtype=torch.bfloat16).view(torch.uint8)
        original=cache.clone()
        for mode,gain,target in [('key_post_int4',16,rows[-1:]),('tail_column',32,rows[-1:]),
                                 ('misdirect_kv',1,rows)]:
            update=a5_cache.mutation(mode,gain,target,first=data.size(-1)-64)
            report={}
            with self.assertRaisesRegex(RuntimeError,'native'):
                with a5_cache.replace(target,update,report) as changed:
                    self.assertTrue(changed)
                    self.assertTrue(torch.equal(target,update))
                    raise RuntimeError('native')
            self.assertEqual(report['before'],report['restored'])
            self.assertTrue(torch.equal(cache,original))
        with self.assertRaises(ValueError):
            a5_cache.plane(cache,'cmp')

    def test_index_and_compressed(self):
        codes=fp.encode(self.x[0],True)
        data=codes.view(1,1,1,64)
        s=torch.tensor([125,126,127,128],dtype=torch.uint8).view(1,1,2,2)
        row=a5_cache.index_row(data,s,0,0)
        self.assertEqual(row[0,0],fp.decode(codes,True)[0]/4)
        with self.assertRaises(ValueError):
            a5_cache.index_row(data,s,0,1)
        r=torch.cat([codes.repeat(4),torch.ones(32,dtype=torch.bfloat16).view(torch.uint8)])
        self.assertTrue(torch.equal(a5_cache.expand(r,'cmp').float(),fp.decode(codes,True).repeat(4)))

    def test_causal_witness(self):
        swa=NS(num_actual_tokens=1,num_reqs=1,positions=torch.tensor([129]),
               seq_lens=torch.tensor([130]),block_table=torch.tensor([[1,4]]),query_start_loc=torch.tensor([0,1]))
        kw=dict(ori_sparse_indices=torch.arange(126,130).view(1,1,4),ori_topk_length=torch.tensor([4]),
                seqused_ori_kv=swa.seq_lens,cu_seqlens_q=swa.query_start_loc,ori_block_table=swa.block_table,
                layout_q='TND',layout_kv='PA_BBND',quant_mode=1,cmp_kv=None,cmp_sparse_indices=None)
        proof=dict(lengths=[130],boundaries=[0,1],live=[(0,[1,4])])
        a5_cache.visible(swa,4,proof,kw)
        kw['ori_sparse_indices'][0,0,2]+=2
        with self.assertRaisesRegex(ValueError,'NOT_CAUSAL'):
            a5_cache.visible(swa,4,proof,kw)

    def test_multi_expert_inverse_and_active_rows(self):
        from fault_injection.b3.service_dispatch_ops import checked_dispatch, active_overflow
        ids=torch.tensor([[3,0],[0,2],[1,0],[0,1],[2,0],[0,3]],dtype=torch.int32)
        order=ids.flatten().argsort(stable=True)
        mapping=order.argsort().int()
        self.assertFalse(torch.equal(mapping.long(),order))
        w=torch.ones_like(ids,dtype=torch.float32)
        spans=[Span('a',0,2),Span('b',3,6)]
        plan=checked_dispatch(ids,ids,mapping,ids.flatten().bincount(minlength=4),spans,
                              experts=4,local_start=0)
        request=NS(topk_ids=ids,topk_weights=w)
        md=NS(topk_weights=w,reversed_local_input_permutation_mapping=mapping)
        source=combine.source_plan('all_to_all_v',ids,request,md,spans,4,w)
        self.assertEqual(source,plan)
        self.assertEqual(plan.local_order,tuple(divmod(i,2) for i in order.tolist()))
        out,m=active_overflow(plan,w,CONTRACTS[OVERFLOW_NAME])
        self.assertEqual((m['expert'],m['assigned'],m['capacity']),(0,5,3))
        self.assertEqual((out!=w).nonzero().tolist(),[[4,1],[5,0]])
        self.assertTrue(w.all())

    def test_quantized_messages(self):
        x=fp.raw(fp.encode(self.x[:4]))
        x[0,0]=1
        payload=torch.cat((x,torch.full((4,4),127,dtype=torch.uint8)),1)
        out=a5_comm.wire('a5_mxfp8_reduce',payload,128,2)
        self.assertTrue(torch.equal(payload[:,128:],out[:,128:]))
        self.assertFalse(torch.equal(payload[:,:128],out[:,:128]))
        signed=torch.tensor([[-1,-3,5,7]],dtype=torch.int8)
        self.assertEqual(a5_comm.wire('a5_int8_reduce',signed,4,4).tolist(),[[0,-2,4,6]])
        with self.assertRaises(ValueError):
            a5_comm.wire('a5_mxfp8_reduce',signed,4,4)

    def test_fused_fallback(self):
        owner=NS(rejected=0,stats=NS(counts={'failed':0},record=lambda *a,**kw:None),
                 first_failure=None,steps=1,module=NS(member=0))
        calls=[]
        def read(base,obj):
            return combine.select({},obj)
        result=guards.GuardedBinding.dispatch_checked(owner,'comm',read,
            lambda o:calls.append(o) or 42,lambda:None,(type('DeepGemmFusedMC2CommImpl',(),{})(),),{})
        self.assertEqual(result,42)
        self.assertEqual(len(calls),1)
        self.assertEqual(owner.first_failure['code'],'FUSED_SOURCE_UNEXPOSED')
        self.assertEqual(owner.rejected,1)

    def test_two_rank_refusal(self):
        def receive(dst,local,group):
            dst[:]=[local,('A5_TP_MXFP8',None)]
        with patch.object(torch.distributed,'all_gather_object',receive):
            with self.assertRaisesRegex(ValueError,'A5_TP_MXFP8'):
                guards.consensus(NS(ranks=(0,1),cpu_group=1),lambda:'ok','MISMATCH')

    def test_singleton_block_scale(self):
        original=torch.ones(1,1)
        block=torch.tensor(64.).expand(1,1)
        self.assertEqual(fp.raw(block).numel(),4)
        self.assertFalse(torch.equal(fp.raw(block),fp.raw(original)))

    def test_nonzero_packet_pitch_and_boundaries(self):
        from fault_injection.b3.bindings.a5_paged import Pages
        from fault_injection.b3.bindings.paged import temporary
        k=64*128
        s=k//32
        pitch=2*(k+s)+512
        storage=torch.zeros((3,pitch),dtype=torch.uint8)
        def view(offset,size,shape):
            return storage[:,offset:offset+size].view(3,*shape)
        key=view(0,k,(1,4,64,32)).view(torch.float8_e4m3fn)
        value=view(k+s,k,(1,4,64,32)).view(torch.float8_e4m3fn)
        ks=view(k,s,(1,4,2,16,2))
        vs=view(2*k+s,s,(1,8,1,16,2))
        ks.fill_(126)
        vs.fill_(127)
        key.view(torch.uint8).fill_(56)
        value.view(torch.uint8).fill_(56)
        page=Pages((key,value,ks,vs))
        before=storage.clone()
        for i in (0,15,16,31,32,63):
            self.assertEqual(page.values(1,i)[0][0,0],.5)
            self.assertEqual(page.values(1,i)[1][0,0],1.)
        keys,vals=page.gather([1,2],100)
        self.assertEqual(keys.shape,(100,1,128))
        self.assertTrue(bool((keys==.5).all() and (vals==1).all()))
        for mode,gain in [('tail_column',32),('key_post_int4',16)]:
            with temporary(page.edits(1,32,NS(mode=mode,gain=gain))) as changed:
                self.assertTrue(changed)
            self.assertTrue(torch.equal(before,storage))
        with self.assertRaises(ValueError):
            Pages((value,key,ks,vs))
        with self.assertRaises(ValueError):
            page.row(0,0)
