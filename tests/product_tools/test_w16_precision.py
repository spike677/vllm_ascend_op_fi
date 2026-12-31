"""W16 arithmetic, single-request FIA invariants and ledger compatibility."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch

from dcatpfi_tools.service_paired_commands import standard_names
from fault_injection.b3 import service_catalogue as cat
from fault_injection.b3.bindings import tiling
from fault_injection.b3.bindings.declarations import catalogue
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.quant_squeeze_join import SqueezeCounters
from fault_injection.b3.service_matmul_ops import fused_cast
from fault_injection.b3.service_position_ops import logical_rows
from fault_injection.b3.service_projection import linear_compute
from fault_injection.b3.service_nonfinite_ops import substitute, confirm


class Ledger(unittest.TestCase):
    def test_union(self):
        union = set()
        for path in sorted((Path(__file__).resolve().parents[2]/'models').glob('*.model.json')):
            doc = json.loads(path.read_bytes())
            rows = catalogue(doc)
            self.assertEqual(len(rows),45)
            self.assertEqual(rows[cat.PCP_NAME]['reason'],'PCP_NOT_ENABLED')
            self.assertEqual([n for n,r in catalogue(doc,pcp_size=4).items() if r['status']=='candidate'],
                             [cat.PCP_NAME])
            for n in cat.ONLINE_ADDITIONS:
                self.assertIn(n,rows)
                if rows[n]['status']!='candidate':
                    self.assertIn(n,cat.TILING_NAMES)
                    self.assertEqual(rows[n]['status'],'not_applicable')
            branch=doc['layer_roles']['roles']['attention_key_mass']['adapters']
            if 'qsa_denominator' in branch:
                self.assertEqual(rows[cat.PAGE_TILING]['reason'],'KERNEL_FIXED_BLOCK_SIZE_128')
            if 'mla_denominator' in branch:
                self.assertEqual(rows[cat.QUERY_TILING]['status'],'candidate')
                self.assertEqual(rows[cat.PAGE_TILING]['reason'],'SPARSE_PAGE_TILING_UNPROVEN')
            union.update(n for n,r in rows.items() if r['status']=='candidate')
        self.assertEqual(len(union),44)
        self.assertEqual({cat.describe(n,'q4')['row'] for n in union},cat.NATIVE_RUNTIME_ROWS)
        self.assertEqual(cat.NATIVE_RUNTIME_ROWS|{8},set(range(1,42))-cat.OUT_OF_SCOPE)
        self.assertFalse(cat.OFFLINE_ONLY)

    def test_causal_swa(self):
        q=torch.arange(205,dtype=torch.bfloat16).view(-1,1,1)
        proof=dict(lengths=[222],boundaries=[0,205],left=127)
        kw=dict(ori_mask_mode=4,ori_win_left=127,ori_win_right=0,cmp_mask_mode=0,
                cmp_ratio=0,layout_q='TND',layout_kv='PA_BBND',sinks=torch.randn(1),
                seqused_ori_kv=torch.tensor([222]),cu_seqlens_q=torch.tensor([0,205]))
        calls=[]
        def kernel(x,**k):
            self.assertIs(kw['sinks'],k['sinks'])
            self.assertEqual(k['cu_seqlens_q'].tolist(),[0,len(x)])
            self.assertEqual(k['seqused_ori_kv'].item(),18+int(x[-1].item()))
            self.assertEqual(k['metadata']['max_seqlen_q'],len(x))
            calls.append(len(x))
            return (x,)
        out,facts=tiling.partition_swa(kernel,q,kw,q,proof,91,lambda *a,**k:k)
        self.assertIs(q,out)
        self.assertEqual(facts['changed'],0)
        self.assertEqual(calls,[205,205,91,91,23,91,91,23])

    def test_aliases(self):
        entries = standard_names()
        self.assertEqual(len(entries),54)
        new = {cat.SERVICE_ONLY[n]['public'] for n in cat.ONLINE_ADDITIONS}
        old = sorted((a,n,line,role) for a,(n,line,role) in entries.items() if n not in new | {'vision.operand_quant','sampling.exponential_noise'})
        self.assertEqual(len(old),47)
        self.assertEqual(hashlib.sha256(repr(old).encode()).hexdigest(),'79060fdfab49739b30ba9e39406e2da37ced6bc7b44415ef3f03048c1dca055d')

    def test_claims(self):
        for n in cat.ONLINE_ADDITIONS:
            self.assertEqual(cat.describe(n,'q4')['fidelity'],'算子边界等价近似')
        self.assertEqual(cat.fidelity(21),'原机理一致')
        self.assertEqual(cat.fidelity(41),'算子边界等价近似')
        for n in ('b3.row22.position_row_swap',cat.NONFINITE_NAME):
            self.assertEqual(cat.describe(n,'q4')['fidelity'],'输出效果代理')


class Arithmetic(unittest.TestCase):
    def test_signed_byte_wrap(self):
        for stride in (128,256,512):
            period = 32768//stride
            positions = torch.arange(period*3+3,dtype=torch.int32)
            before = positions.clone()
            result = logical_rows(positions,[Span('one',0,len(positions)-1)],4096,
                                  'offset_wraparound',stride=stride)
            self.assertTrue(torch.equal(result[:-1],before[:-1]%period))
            self.assertEqual(int(result[-1]),int(before[-1]))
            self.assertTrue(torch.equal(before,positions))

    def test_wrap_guard(self):
        for stride in (None,0,-1,32769,65536):
            with self.assertRaisesRegex(ValueError,'POSITION_STRIDE'):
                logical_rows(torch.arange(4),[Span('one',0,4)],10,'offset_wraparound',stride=stride)
        with self.assertRaisesRegex(ValueError,'POSITION_NOT_LINEAR_TEXT'):
            logical_rows(torch.tensor([15,16]),[Span('one',0,2)],16,'offset_wraparound',stride=128)

    def test_stride_and_mrope(self):
        for stride in (31,96,160,192,320,384,32768):
            n=32768//stride+4
            x=torch.arange(n)
            pos=x.repeat(3,3)
            pos[1,1]+=3
            pos[:,n+2]=pos[:,n]
            spans=[Span(str(i),n*i,n*i+n)for i in range(3)]
            got=logical_rows(pos,spans,n,'offset_wraparound',stride=stride)
            self.assertTrue(torch.equal(got[:,:2*n],pos[:,:2*n]))
            want=((x*stride)%32768)//stride
            self.assertTrue(torch.equal(got[:,2*n:],want.expand(3,n)))
            self.assertEqual(int((want!=x).nonzero()[0]),(32768+stride-1)//stride)

    def test_narrow_range(self):
        x=torch.tensor([[4.,5.],[1.,0.],[-7.,6.],[0.,0.]]).bfloat16()
        proof={}
        rows=(0,2,3)
        y=substitute(x,rows,arithmetic=proof)
        self.assertTrue(torch.isposinf(y[0,1]) and torch.isneginf(y[2,0]))
        self.assertTrue(torch.isfinite(x).all())
        self.assertGreater(proof['wide_abs_min'],65504)
        self.assertEqual(proof['operation'],'baddbmm')
        self.assertEqual(confirm(x,y,rows,arithmetic=proof)['changed'],2)
        self.assertTrue(torch.equal(y[[1,3]],x[[1,3]]))
        self.assertEqual((y[0,0],y[2,1]),(4.,6.))
        for i,j in ((0,1),(2,0),(1,0)):
            z=y.clone()
            z[i,j].neg_()
            with self.assertRaisesRegex(ValueError,'RECEIVER_DELTA'):
                confirm(x,z,rows,arithmetic=proof)

    def test_signed_gather(self):
        from fault_injection.b3.bindings.outputs import check_softcap
        x=torch.tensor([[1.,-3.,2.],[6.,4.,5.],[0.,0.,0.]]).bfloat16()
        proof={}
        y=substitute(x,(0,1,2),arithmetic=proof)
        raw=torch.cat((y.flip(1),y),dim=1)
        for cap in (None,20.):
            final=raw.clone() if cap is None else 20*torch.tanh(raw/20)
            def check():
                return check_softcap(y,raw,final,[0,1,2],2,cap,member=1,original=x,arithmetic=proof)
            self.assertEqual(check()['raw_logits'],4)
            final[0,4].neg_()
            with self.assertRaises(ValueError):check()

    def test_tiled_overflow(self):
        from fault_injection.b3.service_nonfinite_ops import natural_overflow
        source=torch.linspace(-19000,28000,4099).bfloat16()
        proof={}
        y=natural_overflow(source,proof)
        self.assertTrue(torch.equal(torch.isinf(y),source!=0))
        self.assertTrue(torch.equal(y<0,source<0))
        self.assertEqual(proof['overflow_rows'],int((source!=0).sum()))
        self.assertGreater(proof['wide_abs_max'],proof['wide_abs_min'])

    def test_split_norm_capacity_is_not_a_shape_gate(self):
        from fault_injection.b3.service_position_ops import split_reduce
        x=torch.arange(129).bfloat16().expand(8193,16,129)
        gamma=torch.ones(129)
        ref=split_reduce(x[:1],gamma,1.e-6,0,63)
        actual=split_reduce(x,gamma,1.e-6,0,63)
        self.assertTrue(torch.equal(actual,ref.expand_as(actual)))

    def test_tp_tiles_use_one_local_scale(self):
        from unittest.mock import patch
        from fault_injection.b3 import service_tp_operand as tp
        gen=torch.Generator().manual_seed(83)
        for x in (torch.zeros(5,9),torch.randn(5,9,generator=gen)):
            x=x.bfloat16()
            if x.count_nonzero():x[-1,-1]=109
            baseline=tp.prepare(x,5,9)
            with patch.object(tp,'_TILE',7):
                streamed=tp.prepare(x,5,9)
                streamed.verify_source(x)
                self.assertTrue(torch.equal(streamed.tensor,baseline.tensor))
                for attr in ('original_sha256','send_sha256','step_fp32','changed'):
                    self.assertEqual(getattr(streamed,attr),getattr(baseline,attr))

    def test_range_extremes_and_zeros(self):
        x=torch.tensor([[-1.e6],[1.e-37],[-32800.],[-0.],[1.e34]]).bfloat16()
        rows=tuple(range(len(x)))
        proof={}
        y=substitute(x,rows,arithmetic=proof)
        self.assertEqual(confirm(x,y,rows,arithmetic=proof)['changed'],4)
        self.assertTrue(torch.equal(y<0,x<0))
        a={}
        self.assertIs(substitute(x,(3,),arithmetic=a),x)
        self.assertEqual(a['skip'],'NO_OVERFLOW')
        self.assertEqual(confirm(x,x,(3,),arithmetic=a)['changed'],0)

    def test_cast(self):
        gen = torch.Generator().manual_seed(6)
        for dynamic in (True,False):
            x,w = [torch.randn(16,32,generator=gen).bfloat16() for _ in range(2)]
            kwargs = {}
            if dynamic:
                q = (x*20).to(torch.int8)
                w = (w.t()*20).to(torch.int8).contiguous()
                ts,ws = torch.full((16,),0.05),torch.full((16,),0.05)
                left,right = q.float()*ts[:,None],w.float()*ws
                kwargs.update(q=q,scales=ts,channels=ws)
            else:
                left,right = x.float(),w.t().float()
            native = (left@right).bfloat16()
            saved = native.clone()
            out,proof = linear_compute(native,x,w,[Span('a',1,15)],'fused_cast_boundary',
                                       columns=13,**kwargs)
            diff = (out.view(torch.int16).int()-native.view(torch.int16).int()).abs()
            self.assertEqual(int(diff.max()),1)
            self.assertEqual(proof['changed_elements'],int((diff>0).sum()))
            self.assertEqual(proof['max_ulp'],1)
            self.assertFalse(diff[[0,-1]].any() or diff[:,13:].any())
            self.assertTrue(torch.equal(saved,native))

    def test_cast_no_false_hit(self):
        x = torch.ones((2,4))
        native = torch.zeros((2,2)).bfloat16()
        out,matched = fused_cast(native,x,x.t())
        self.assertEqual(matched,0)
        self.assertTrue(torch.equal(out,native))


class PairedFIA(unittest.TestCase):
    def test_private_pages(self):
        q = torch.ones((1,2,4)).bfloat16()
        k = torch.arange(385*4).view(385,1,4).bfloat16()
        v = k+1
        sizes = []
        def fia(query,key,value,**kw):
            size = kw['block_size']
            sizes.append(size)
            self.assertEqual(kw['input_layout'],'BNSD')
            self.assertEqual(kw['actual_seq_lengths_kv'],[385])
            self.assertEqual(kw['block_table'].tolist(),[list(range(len(key)))])
            for src,copy in [(k,key),(v,value)]:
                self.assertNotEqual(src.data_ptr(),copy.data_ptr())
                self.assertTrue(torch.equal(src.flatten(),copy.flatten()[:src.numel()]))
                self.assertFalse(copy.flatten()[src.numel():].any())
            return query,None
        a,b = tiling.decode(fia,q,k,v,1.,192)
        self.assertEqual(sizes,[128,128,192,192])
        self.assertIs(tiling.compare(q,a,b)[0],q)

    def test_table_order_and_last_slot(self):
        k = torch.arange(384*4).reshape(3,128,1,4).bfloat16()
        v = k.clone()+1
        a = NS(key_cache=k,value_cache=v,sliding_window=None,num_kv_heads=1,head_size=4)
        table = torch.tensor([[2,0,1]])
        m = NS(block_tables=table,slot_mapping=torch.tensor([136]))
        args = k,v,128,table,[265]
        x,y = tiling.history(a,m,args,265,1)
        self.assertTrue(torch.equal(x,torch.cat([k[2],k[0],k[1,:9]])))
        self.assertTrue(torch.equal(y[-1],v[1,8]))
        m.slot_mapping[0] = 8
        with self.assertRaisesRegex(ValueError,'PAGED_BLOCKS'):
            tiling.history(a,m,args,265,1)

    def test_exact_prefix(self):
        q = torch.arange(205).reshape(-1,1,1).bfloat16()
        k = torch.arange(217).reshape(-1,1,1).bfloat16()
        lengths = []
        mask = object()
        def fia(x,key,value,**kw):
            self.assertIs(kw['atten_mask'],mask)
            self.assertEqual(kw['sparse_mode'],3)
            self.assertEqual(kw['actual_seq_lengths'],[len(x)])
            self.assertEqual(kw['actual_seq_lengths_kv'],[len(key)])
            lengths.append((len(x),len(key)))
            self.assertTrue(torch.equal(key,k[:int(x[-1])+13]))
            return value[-len(x):],None
        a,b = tiling.prefill(fia,q,k,k,1.,91,mask)
        self.assertEqual(lengths,[(205,217)]*2+[(91,103),(91,194),(23,217)]*2)
        self.assertTrue(torch.equal(a,k[12:]) and torch.equal(a,b))

    def test_layout_and_stability(self):
        a,b,c = [torch.tensor(t).bfloat16() for t in ([1,2,3],[2,2,3],[4,3,3])]
        out,facts = tiling.compare(a,b,c)
        self.assertEqual(out.tolist(),[1,3,3])
        self.assertEqual(facts,dict(anchored=2,differences=2,changed=1))
        with self.assertRaisesRegex(ValueError,'TILING_UNSTABLE'):
            tiling.repeat(iter([b,c]).__next__)

    def test_single_page_or_invalid(self):
        for n in (128,192):
            a = NS(head_size=4,num_heads=2,num_kv_heads=1)
            meta = NS(num_actual_tokens=1,attn_state=NS(name='DecodeOnly'),causal=True,
                      actual_seq_lengths_q=[1])
            owner = NS(active=lambda:True,frame=(None,{'a':1}),spec=cat.CONTRACTS[cat.PAGE_TILING],
                       spans=lambda n:[Span('a',0,n)],stats=SqueezeCounters(),reader=None,details={},source=None)
            calls = []
            def native(*args):
                calls.append(1)
                tiling.params(owner,'path',lambda:(None,None,128,None,[n]))
                return sentinel
            sentinel = torch.zeros(1,2,4).bfloat16()
            args = (sentinel,None,None,None,meta,sentinel)
            self.assertIs(tiling.forward(owner,'path',a,native,*args),sentinel)
            self.assertEqual(owner.stats.skipped['NO_TILING_DELTA'],1)
            self.assertEqual(calls,[1])
            self.assertIsNone(owner.source)

    def test_two_global_fia_frames_and_zero_delta(self):
        import sys
        from unittest.mock import patch
        from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
        from fault_injection.b3.bindings.execution import LinearBinding

        class Layer:
            def __init__(self):
                self.attn=NS(impl=NS(forward_impl=self.run,_get_fia_params=self.params,
                    head_size=4,num_heads=8,num_kv_heads=1,scale=.5))
                self.output_gate_proj=NS(forward=lambda x:(x,None))
                self.o_proj=NS(forward=lambda x:x)
            def run(self,q,k,v,cache,meta,out):
                self.attn.impl._get_fia_params(meta)
                return q
            def params(self,meta):
                return None,None,128,object(),meta.history

        live=object.__new__(LinearBinding)
        live.module=NS(branch='standard_attention_denominator')
        live.items=tuple(('layers.'+str(n),Layer()) for n in (3,7))
        live.spec=cat.CONTRACTS[cat.PAGE_TILING]
        live.pins,live.details,live.stats=[],{},SqueezeCounters()
        live.frame=live.source=live.reader=live.pending=live.thread=None
        live.rejected=0
        live.first_failure=None
        live.steps=1
        live.active=lambda:True
        live.spans=lambda rows:[Span('a',0,1),Span('b',1,2)]
        live.record=lambda *a,**kw:live.stats.record('CHANGED')
        meta=NS(num_actual_tokens=2,attn_state=NS(name='DecodeOnly'),causal=True,
                actual_seq_lengths_q=[1,2])
        q=torch.ones(2,8,4).bfloat16()
        def pages(a,m,observed,n,length,**kw):
            return (torch.ones(n,1,4).bfloat16(),)*2
        def fia(x,k,v,**kw):
            return (x+int(kw['block_size']==192 and kw['actual_seq_lengths_kv'][0]>4096),None)
        tiling.install(live)
        self.assertEqual(len(live.pins),8)
        try:
            with patch.dict(sys.modules,{'torch_npu':NS(npu_fused_infer_attention_score=fia)}), \
                 patch.object(tiling,'history',pages):
                for n in (3500,4608,3500):
                    meta.history=[n,n+1]
                    for path,m in live.items:
                        y=m.attn.impl.forward_impl(q,None,None,None,meta,q)
                        gate=m.output_gate_proj.forward(q.flatten(1))[0]
                        m.o_proj.forward(y.flatten(1)*gate.sigmoid())
                        row=live.details[path]
                        self.assertEqual((row['requests'],row['anchored'],row['q_heads'],row['kv_heads']),
                                         (2,64,8,1))
                        self.assertEqual((row['original'],row['alternate'],row['history']),(128,192,n+1))
                        self.assertIsNone(live.reader)
                        if n==3500:
                            self.assertIs(y,q)
                            self.assertEqual((row['code'],row['differences']),('NO_TILING_DELTA',0))
                        else:
                            self.assertEqual((row['reader'],row['changed']),('o_proj',64))
                for row in live.details.values():
                    self.assertEqual((row['hits'],row['skips'],row['last_hit']['history']),(1,2,4609))
                self.assertEqual(live.stats.skipped['NO_TILING_DELTA'],4)
        finally:
            SqueezeV2.detach(live)
        self.assertFalse(live.pins)

    def test_first_consumer(self):
        q = torch.ones(1,4).bfloat16()
        calls = []
        owner = NS(active=lambda:True,reader=dict(path='layer',private=q,facts=dict(changed=1)),
                   module=NS(branch='standard_attention_denominator'),details={},
                   record=lambda *a,**k:calls.append(k))
        tiling.sigmoid(owner,'layer',lambda:(q,None))
        x = q.sigmoid()*q
        self.assertIs(tiling.consume(owner,'layer',lambda t:t,x),x)
        self.assertEqual(calls,[dict(published=1,consumed=1,gated=1,direct=0)])
        self.assertIsNone(owner.reader)
        self.assertEqual(owner.details['layer']['reader'],'o_proj')


class DynamicLayout(unittest.TestCase):
    def test_nonfinite_selects_distinct_columns(self):
        from unittest.mock import patch
        from fault_injection.b3 import service_worker as worker, service_reduction_site as site
        with patch.object(worker,'identify',return_value=worker.Q4), \
                patch.object(site,'candidate',return_value=({},None,None)) as select:
            for name in (cat.FP16_RANGE,cat.NONFINITE_NAME):
                worker.for_operation(None,{},name)
                select.assert_called_with(None,{},name=name)

    def test_cartesian_replicas(self):
        from dcatpfi_tools.service_replicas import verify_identity
        from fault_injection.b3.service_snapshot_ownership import Owners
        for dp,tp,cp in ((1,1,1),(3,4,2),(2,2,3)):
            width=tp*cp
            world=list(range(9,9+dp*width*7,7))
            order=[world[i::dp][::-1] for i in range(dp)]
            front=dict(dp=dp,width=width,pcp=cp,run='r',ep_enabled=False,profile='q4')
            workers={i:[] for i in range(dp)}
            ids=[]
            for d,team in enumerate(order):
                for k,r in enumerate(team):
                    a,b=divmod(k,tp)
                    groups=dict(tp=team[a*tp:a*tp+tp],pcp_group=team[b::tp],ep=None,rank=r,profile='q4')
                    g=dict(**groups,run='r',dp=[row[k] for row in order],world=world,engine=d,worker_rank=k)
                    x=dict(**groups,replica=g,boot=str(r),software=dict(sha256='wheel'),
                           plugin=False,measure=False,eager=True,prefix=True,async_scheduling=True,
                           hardware='mock',capacity=1,versions={},
                           runtime=dict(model_role='qkv',tp_size=tp,pcp=cp,dp=dp,ep_enabled=False))
                    ids.append(x)
                    workers[d].insert(0,dict(rank=r,identity=x,boot=str(r)))
            actual=verify_identity(front,workers,'wheel')
            self.assertEqual(list(actual.values()),order)
            census=dict(**front,apis=[0],api_count=1,lb='internal',phase='startup',
                        tp=actual,ep=None,boots={r:str(r) for r in world})
            self.assertEqual(Owners.bind(census,ids).members,tuple(r for row in order for r in row))
            if cp>1:
                ids[-1]['pcp_group']=ids[0]['pcp_group']
                with self.assertRaisesRegex(ValueError,'TP_PCP'):
                    verify_identity(front,workers,'wheel')

    def test_qsa_page_and_sparse_granularity(self):
        from fault_injection.b3.service_qsa_pages import gbsa_read, Row, Owner
        row=Row(0,0,Owner('s',0,7*12+4,16),False,12)
        kw=dict(layout_q='TND',layout_kv='PA_BBND',layout_sparse_pattern=4,mask_mode=1,
                residual_block_mode=1,quant_mode=0,block_table=torch.tensor([[1,7]]),
                seqused_kv=torch.tensor([17]),cu_seqlens_q=torch.tensor([0,1]))
        self.assertEqual(row.page(),7)
        self.assertEqual(gbsa_read([row],torch.tensor([[[4]]]),torch.tensor([[1]]),(1,3),kw),
                         [frozenset(range(12,17))])


class Streaming(unittest.TestCase):
    def test_reload_error_does_not_resynchronize_failed_stream(self):
        from unittest.mock import Mock, patch
        from dcatpfi_tools import service_dedicated as control, service_dedicated_worker as worker
        failed=Mock(side_effect=RuntimeError('stream error'))
        reason={'attempted':True,'verified':False,'reason':'copy failed'}
        doc=dict(rank=0,boot='a',restart_required=True,recovery_required=True,hooks=0,
                 final={'reload':reason},release_allowed=False,recovery_proven=False)
        with patch.object(worker,'encoder_receipt',return_value={}) as encoder:
            terminal=worker._step_receipt(doc,NS(key=None),None,failed)
            failed.assert_not_called()
            encoder.assert_not_called()
            self.assertFalse(terminal['synchronized'])
            self.assertEqual(terminal['final']['reload'],reason)
            peer=worker._step_receipt(dict(rank=1,boot='b'),None,None,lambda:None)
            self.assertTrue(peer['synchronized'])
            encoder.assert_called_once()
            evidence={'operation':'stop'}
            with self.assertRaises(control.RestartPending):
                control.check_recovery_group([terminal,peer],[(0,1)],{'0':'a','1':'b'},'applied',evidence)
            hold=evidence['recovery_hold']
            self.assertEqual(hold['verified_members'],[0,1])
            self.assertFalse(hold['release_allowed'])
            with self.assertRaisesRegex(RuntimeError,'stream error'):
                worker._step_receipt(dict(final={'reload':{'verified':True}}),None,None,failed)

    def test_reload_wait_survives_shard_io(self):
        names={n for n,c in cat.NATIVE_CONTRACTS.items() if c.persistent}
        self.assertIn(cat.VOCAB_NAME,names)
        self.assertIn(cat.EXPERT_BIT,names)
        self.assertTrue({'weight','weight_scale'}<={cat.NATIVE_CONTRACTS[n].mode for n in names})
        for seconds in (50,150,600):
            for n in (*names,cat.PAGE_TILING,None,{},'unknown'):
                actual=cat.mutation_timeout(n,seconds,native=True)
                if type(n)is str and n in names:
                    self.assertIsNone(actual)
                else:
                    self.assertEqual(actual,seconds)
                self.assertEqual(cat.mutation_timeout(n,seconds,native=False),seconds)

    def test_socket_wait_only_after_persistent_request(self):
        from unittest.mock import patch,MagicMock
        from dcatpfi_tools import service_socket as channel
        from fault_injection.b3 import service_model_manifest,bindings
        import stat
        target=MagicMock()
        target.lstat.return_value=NS(st_mode=stat.S_IFSOCK|0o600,st_uid=7)
        with (patch.object(channel,'address',return_value=target),
              patch.object(channel.socket,'AF_UNIX',1,create=True),
              patch.object(channel.os,'geteuid',return_value=7,create=True),
              patch.object(service_model_manifest,'service',return_value=None),
              patch.object(bindings.config,'settings',return_value=object())):
            for action,payload,slow in [('enable',{'name':cat.VOCAB_NAME},True),
                    ('clean',{'expected':{'name':cat.VOCAB_NAME}},True),
                    ('clean',{'expected':{'name':cat.PAGE_TILING}},False),
                    ('status',{},False)]:
                sock=MagicMock()
                sock.makefile.return_value.__enter__.return_value.readline.return_value=b'{"exit_code":0}\n'
                with patch.object(channel.socket,'socket') as create:
                    create.return_value.__enter__.return_value=sock
                    channel.call(action,payload)
                self.assertEqual([c.args[0]for c in sock.settimeout.call_args_list],
                                 [600,None]if slow else [600])
                steps=[c[0] for c in sock.method_calls]
                if slow:self.assertLess(steps.index('sendall'),steps.index('settimeout',1))

    def test_native_reload_context_and_local_proof(self):
        import contextlib
        from unittest.mock import patch
        from fault_injection.b3.bindings import restart
        from fault_injection.b3.service_projection import Projection
        for mode in ('weight','weight_scale'):
            spec=next(c for c in cat.CONTRACTS.values() if c.mode==mode)
            for outcome in ('ok','drift','dummy','rebuilt','wrong_copy'):
                cfg=NS()
                runner=NS(vllm_config=cfg)
                calls=[]
                @contextlib.contextmanager
                def scoped(config):
                    self.assertIs(config,cfg)
                    calls.append('enter')
                    try:
                        yield
                    finally:
                        calls.append('exit')
                def load():
                    calls.append('reload')
                    if outcome=='dummy':
                        raise NotImplementedError('dummy')
                    if outcome in ('ok','rebuilt','wrong_copy'):
                        for name,tensor in stored.items():
                            if name!='weight_scale_fp32' or outcome=='ok':
                                getattr(m,name).copy_(tensor)
                        if outcome!='ok':
                            m.weight_scale_fp32=m.weight_scale.float()
                            if outcome=='wrong_copy':
                                m.weight_scale_fp32[-1]+=1
                worker=NS(vllm_config=cfg,model_runner=runner,reload_weights=load)
                m=NS(weight=torch.arange(65540).to(torch.int8).view(2,-1),
                     weight_scale=torch.tensor([1,2,3,4],dtype=torch.bfloat16))
                original=m.weight_scale_fp32=m.weight_scale.float()
                lease=restart.RestartOperands(m,Projection(mode,spec.gain),authorized=True)
                stored={name:t.clone() for name,t in lease.operands().items()}
                for t in stored.values():
                    self.assertLessEqual(max(v.numel()*v.element_size() for v in restart._blocks(t)),65536)
                prior=restart.before_fields(m,spec,{})
                b=NS(reload_worker=worker,runner=runner,target=m,live=NS(pins=[]),matches=lambda:False,
                     owns_target=lambda r:r is runner,_snapshot=lambda t:restart.before_fields(t,spec,{}),
                     before=prior)
                lease.install()
                self.assertFalse(lease.changes)
                self.assertEqual(prior,restart.installed_before(lease))
                self.assertNotEqual(prior,b._snapshot(m))
                report={}
                with patch.dict('sys.modules',{'vllm.config':NS(set_current_vllm_config=scoped)}):
                    ok=restart.recover(b,lease,report,123,'applied')
                self.assertEqual(ok,outcome in ('ok','rebuilt'))
                if ok:
                    self.assertIs(m.weight_scale_fp32,original)
                    self.assertEqual(report['reload']['rebound_fp32'],int(outcome=='rebuilt'))
                elif outcome=='wrong_copy':
                    self.assertIn('RELOAD_DERIVED_BYTES',report['reload']['reason'])
                self.assertEqual(calls,['enter','reload','exit'])
                self.assertEqual(report['reload']['verified'],ok)
                self.assertEqual(report['reload']['before'],prior)
                self.assertEqual(report['reload']['snapshot_bytes'],0)
                if ok:
                    self.assertEqual([r['restored_sha256'] for r in report['physical_recovery']],prior)
                else:
                    self.assertTrue(worker._dcat_restart_required)

    def test_vocabulary_streamed_large_tied_head(self):
        from fault_injection.b3.service_vocabulary_ops import VocabularyPatch
        from fault_injection.b3.bindings.restart import installed_before,before_fields
        from unittest.mock import patch
        ids=list(range(257))
        w=torch.randn(258,8192,generator=torch.Generator().manual_seed(99)).bfloat16()
        head=NS(weight=w,shard_indices=NS(org_vocab_start_index=0,org_vocab_end_index=len(w)))
        initial=w.clone()
        spec=cat.CONTRACTS[cat.VOCAB_NAME]
        prior=before_fields(head,spec,dict(dispatch=dict(tokens=ids)))
        lease=VocabularyPatch(head,dict(tokens=ids,owner=1,local={'1':ids}),1,spec)
        with patch('fault_injection.b3.service_vocabulary_ops.RowSnapshot',side_effect=AssertionError):
            lease.install(streaming=True)
        self.assertFalse(lease.changes)
        self.assertEqual(prior,installed_before(lease))
        self.assertEqual(lease.profile['shape'],[257,8192])
        self.assertTrue(torch.equal(w[-1],initial[-1]))
        self.assertFalse(torch.equal(w,initial))
        with self.assertRaisesRegex(ValueError,'VOCAB_RELOAD_BYTES'):
            lease.reloaded()
        w.copy_(initial)
        self.assertEqual([lease.reloaded()[0]['restored_sha256']],prior)

    def test_batched_swa_preserves_each_prefix(self):
        q=torch.arange(9,dtype=torch.bfloat16).view(9,1,1)
        proof=dict(lengths=[15,1,18],boundaries=[0,4,5,9],left=127)
        kw=dict(ori_mask_mode=4,ori_win_left=127,ori_win_right=0,cmp_mask_mode=0,
                cmp_ratio=0,layout_q='TND',layout_kv='PA_BBND',sinks=torch.randn(1),
                seqused_ori_kv=torch.tensor(proof['lengths']),cu_seqlens_q=torch.tensor(proof['boundaries']),
                ori_block_table=torch.tensor([[8],[9],[10]]))
        def kernel(x,**kwargs):
            page=int(kwargs['ori_block_table'].item())
            self.assertIn(page,(8,10))
            self.assertEqual(kwargs['seqused_ori_kv'].item(),int(x[-1].item())+(12 if page==8 else 10))
            return (x+1 if len(x)==2 and page==10 else x,)
        out,facts=tiling.partition_swa(kernel,q,kw,q,proof,2,lambda *a,**k:k)
        self.assertEqual(facts['requests'],3)
        self.assertEqual(facts['changed_requests'],1)
        self.assertTrue(torch.equal(out[:5],q[:5]))
        self.assertTrue(torch.equal(out[5:],q[5:]+1))
