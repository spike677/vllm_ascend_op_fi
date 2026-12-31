"""August ledger and native operation boundaries on a CPU without model weights."""
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_catalogue as cat
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.quant_squeeze_join import invoke_qmm, SqueezeCounters
from fault_injection.b3.service_position_ops import normalized_operand
from fault_injection.b3.service_projection import linear_compute, Projection
from fault_injection.b3.service_vocabulary_ops import VocabularyPatch, RowSnapshot
from fault_injection.b3.service_vocabulary_site import select_rows, tokens_for
from fault_injection.b3.service_vocabulary_group import block_owner
from dcatpfi_tools.b3_public_names import service_commands
from dcatpfi_tools.service_paired_commands import standard_names


class OriginalLedger(unittest.TestCase):
    def test_anchors(self):
        raw=''.join(f'{n}\t{cat.AUGUST_TITLES[n]}\n' for n in range(1,42))
        self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(),'64d7f28a95682d1b663ae2112557058b1bdeea61d32cf6f9c8eea66bc180c8e3')
        self.assertEqual(cat.OUT_OF_SCOPE,{1,4,5,25,29,36})
        self.assertEqual(cat.NATIVE_RUNTIME_ROWS,cat.TOPOLOGY_RUNTIME_ROWS-{8})
        self.assertEqual(len(cat.TOPOLOGY_RUNTIME_ROWS),35)
        self.assertEqual({i for i in range(1,42) if cat.fidelity(i)=='输出效果代理'},{26,28})
        self.assertEqual(cat.fidelity(18,'norm_output'),'输出效果代理')
        self.assertEqual(cat.fidelity(18,'split_reduce'),'算子边界等价近似')
        self.assertEqual(cat.fidelity(39),'算子边界等价近似')
        for name,row in [('quant.batch_scale_crowding',15),('quant.scale_overestimate',10),
                         ('attention.alias_write_loss',27),('projection.input_fp16_cast',20),
                         ('norm.split_reduce',18),('quant.early_dequant',31)]:
            entry=service_commands()[name]
            self.assertEqual(entry['source_rows'],[row])
            self.assertEqual(cat.describe(entry['internal_name'])['title'],cat.AUGUST_TITLES[row])

    def test_spelling_compatibility(self):
        old=sorted((a,name,line,role) for a,(name,line,role) in standard_names().items()
                   if name not in {cat.SERVICE_ONLY[n]['public'] for n in cat.ONLINE_ADDITIONS}
                   and name not in ('sampling.exponential_noise','vision.operand_quant','quant.early_dequant','projection.input_fp16_cast','norm.split_reduce'))
        self.assertEqual(len(old),44)
        self.assertEqual(hashlib.sha256(repr(old).encode()).hexdigest(),'ffc5954d7a1db587889ca1e51c4e10e56057171d7539cea1b61a79da1c27f221')

    def test_int32_wrap_offline_arithmetic_only(self):
        # Scalar offset only. Never form an invalid pointer or allocate this table.
        for row,expected in ((1<<21,-(1<<31)),((1<<22)+3,3072)):
            offset=torch.tensor(row,dtype=torch.int32)*1024
            self.assertEqual(offset.item(),expected)
            self.assertNotEqual(offset.item(),row*1024)


class Compute(unittest.TestCase):
    def setUp(self):
        self.spans=(Span('s',0,2),Span('t',3,4))
        self.g=torch.Generator().manual_seed(111)

    def test_split_norm(self):
        for shape in ((5,127),(5,3,128),(5,2,31)):
            x=torch.randn(shape,generator=self.g).bfloat16()
            gamma=torch.randn(shape[-1],generator=self.g)
            for offset in (0,1):
                y=(x.float()*torch.rsqrt(x.float().square().mean(-1,True)+1.e-6)*(gamma+offset)).bfloat16()
                got=normalized_operand(y,self.spans,'split_reduce',x=x,gamma=gamma,
                                       epsilon=1.e-6,weight_offset=offset)
                parts=torch.stack([p.float().sum(-1).bfloat16() for p in x.square().split(63,-1)],-1)
                moment=parts.float().sum(-1,True).bfloat16()/shape[-1]
                reference=(x*torch.rsqrt(moment+1.e-6))*(gamma+offset).bfloat16()
                self.assertTrue(torch.equal(got[[0,1,3]],reference[[0,1,3]]))
                self.assertTrue(torch.equal(got[[2,4]],y[[2,4]]))
                self.assertFalse(torch.equal(got,y))

    def test_nonfinite_rejected(self):
        x=torch.full((5,4),1e30,dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError,'NONFINITE'):
            normalized_operand(x,self.spans,'split_reduce',x=x,gamma=torch.ones(4),epsilon=1.e-6)
        with self.assertRaisesRegex(ValueError,'NONFINITE'):
            linear_compute(x,x,torch.eye(4).bfloat16(),self.spans,'input_fp16_cast')

    def test_qmm_and_partial_columns(self):
        x=torch.randn((5,128),generator=self.g).bfloat16()
        q=torch.randint(-120,121,x.shape,dtype=torch.int8,generator=self.g)
        w=torch.randint(-100,101,(128,1050),dtype=torch.int8,generator=self.g)
        ts=torch.rand(5,1,generator=self.g)*0.02
        ws=torch.rand(1050,generator=self.g).bfloat16()*0.005
        ws[::3].neg_()
        native=((q.float()@w.float())*ts*ws.float()).bfloat16()
        original=[t.clone() for t in (x,q,w,ts,ws,native)]
        mod=NS(weight=w,weight_scale=ws,weight_offset=torch.ones_like(ws))
        for mode in ('early_dequant',):
            calls=[]
            def operator(*a,**kw):
                calls.append(1)
                return native
            stats=SqueezeCounters()
            result=invoke_qmm(operator,(q,w,ws),dict(pertoken_scale=ts.flatten()),module=mod,
                              source=x,produced=(q,ts),spans=self.spans,spec=Projection(mode),
                              stats=stats,columns=1030)
            self.assertEqual(calls,[1])
            self.assertEqual(stats.counts['hits'],1)
            self.assertGreater(stats.history[-1]['metrics']['changed_elements'],0)
            a=(q.float()*ts).bfloat16()
            b=(w.float()*ws.float()).to(a.dtype)
            want=native.clone()
            for s in self.spans:
                sl=slice(s.start,s.stop)
                want[sl,:1030]=(a[sl]@b[:,:1030]).bfloat16()
            self.assertTrue(torch.equal(result,want))
            self.assertTrue(all(torch.equal(t,ref) for t,ref in zip((x,q,w,ts,ws,native),original)))

    def test_dynamic_cast_feeds_quantized_consumer(self):
        x=torch.tensor([[2.,1e-9],[1.,2.],[3.,4.],[4.,5.],[6.,7.]]).bfloat16()
        q=torch.arange(10,dtype=torch.int8).reshape(5,2)
        ts=torch.ones(5)
        w=torch.tensor([[1,2],[3,4]],dtype=torch.int8)
        ws=torch.tensor([.25,.5])
        zero=torch.tensor([1.,2.])
        bias=torch.tensor([-3.,1.])
        before=x.clone(),q.clone(),ts.clone()
        mod=NS(weight=w,weight_scale=ws)
        seen=[]
        def dq(a):
            seen.append(a.clone())
            return (a*2).to(torch.int8),torch.full((len(a),),.5)
        def qmm(a,b,s,*,pertoken_scale,x2_offset,bias):
            self.assertEqual(a.dtype,torch.int8)
            self.assertIs(x2_offset,zero)
            self.assertIs(b,w)
            self.assertIs(s,ws)
            return ((a.float()*pertoken_scale[:,None])@((w.float()-zero)*s)+bias).bfloat16()
        stats=SqueezeCounters()
        extras=dict(pertoken_scale=ts,x2_offset=zero,bias=bias)
        got=invoke_qmm(qmm,(q,w,ws),extras,module=mod,source=x,produced=(q,ts),
                       spans=self.spans,spec=Projection('input_fp16_cast'),stats=stats,requantize=dq)
        self.assertEqual(len(seen),2)
        self.assertEqual(float(seen[0][0,1]),0)
        self.assertEqual(stats.history[-1]['metrics']['product'],'npu_quant_matmul')
        valid=[0,1,3]
        want=qmm(q,w,ws,**extras)
        want[valid]=(x[valid].half().float()@((w.float()-zero)*ws)+bias).bfloat16()
        self.assertTrue(torch.equal(want,got))
        self.assertTrue(all(torch.equal(a,b)for a,b in zip((x,q,ts),before)))
        # Ordinary BF16 values can survive the FP16 round trip exactly.
        stats=SqueezeCounters()
        x=q.bfloat16()
        invoke_qmm(qmm,(q,w,ws),extras,module=mod,source=x,produced=(q,ts),
                   spans=self.spans,spec=Projection('input_fp16_cast'),stats=stats,
                   requantize=lambda a:(a.to(torch.int8),torch.ones(len(a))))
        self.assertEqual(stats.skipped['NO_NUMERICAL_CHANGE'],1)

    def test_guarded_native_producer_reencodes_only_private_rows(self):
        from fault_injection.b3.bindings.execution import LinearBinding
        import threading
        seen=[]
        def produce(x,*,dst_type=None):
            seen.append((x.clone(),dst_type))
            return x.to(torch.int8),torch.ones(len(x))
        ops=NS(npu_dynamic_quant=produce)
        o=object.__new__(LinearBinding)
        o._init_schedule(None,NS(),ops,Projection('input_fp16_cast'),False)
        o.a5_producer=None
        o.role='projection'  # __new__ bypasses the role assigned in LinearBinding.__init__.
        x=torch.tensor([[1e-9,2],[1,2],[2,3],[3,4],[4,5]]).bfloat16()
        o.thread=threading.get_ident()
        o.frame=({}, {})
        o.reader=('role',None,x,self.spans)
        o._bind(ops,'npu_dynamic_quant',o.quantize)
        try:
            q,s=ops.npu_dynamic_quant(x,dst_type=torch.int8)
            self.assertIs(o.pending[0],q)
            from fault_injection.b3.service_projection import narrowed_packet
            narrowed_packet(x,q,s,self.spans,o.requantize)
            self.assertEqual([(len(a),t) for a,t in seen],[(5,torch.int8),(2,torch.int8),(1,torch.int8)])
            self.assertEqual(float(seen[1][0][0,0]),0)
            self.assertEqual(o.rejected,0)
        finally:
            o.reader=o.source=o.history=o.thread=o.pending=o.frame=None
            o.detach()
        self.assertIs(ops.npu_dynamic_quant,produce)

    def test_offset_and_bias(self):
        x=torch.randn(5,8,generator=self.g).bfloat16()
        q=(x*40).to(torch.int8)
        w=torch.randint(-100,100,(8,24),dtype=torch.int8,generator=self.g)
        ws=torch.rand(24,generator=self.g)*.02
        off=torch.arange(24).float()-3
        ts=torch.rand(5,generator=self.g)
        add=torch.randn(24,generator=self.g)
        a=q.float()*ts[:,None]
        b=(w.float()-off)*ws
        wide=a@b
        native=(wide+add).bfloat16()
        kwargs=dict(q=q,scales=ts,channels=ws,x2_offset=off,bias=add)
        got,_=linear_compute(native,x,w,self.spans,'early_dequant',**kwargs)
        want=((a.bfloat16()@b.bfloat16()).float()+add).bfloat16()
        self.assertTrue(torch.equal(got[[0,1,3]],want[[0,1,3]]))
        got,proof=linear_compute(native,x,w,self.spans,'fused_cast_boundary',**kwargs)
        diff=(got.view(torch.int16).int()-native.view(torch.int16).int()).abs()
        self.assertEqual(int(diff.max()),1)
        self.assertIsNone(proof['split_k'])
        changed=got!=native
        self.assertTrue(torch.equal(got[changed],(wide.bfloat16().float()+add).bfloat16()[changed]))
        self.assertTrue(torch.equal(got[[2,4]],native[[2,4]]))

    def test_float_projection(self):
        x=torch.randn((5,64),generator=self.g).bfloat16()
        w=torch.randn((24,64),generator=self.g).bfloat16()
        native=x@w.t()
        result,detail=linear_compute(native,x,w,self.spans,'input_fp16_cast')
        self.assertEqual(detail['rows'],3)
        self.assertTrue(torch.equal(result[[0,1,3]],(x.half()@w.half().t()).bfloat16()[[0,1,3]]))
        self.assertTrue(torch.equal(result[[2,4]],native[[2,4]]))
        with self.assertRaisesRegex(ValueError,'BF16_ONLY'):
            linear_compute(native,x,w,self.spans,'early_dequant')

    def test_large_projection_tiled_and_w4_not_unpacked(self):
        x=torch.empty(5,8192,dtype=torch.bfloat16,device='meta')
        w=x.new_empty(32768,8192)
        with patch.object(torch,'mm',side_effect=StopIteration) as gemm:
            with self.assertRaises(StopIteration):
                linear_compute(x.new_empty(5,32768),x,w,self.spans,'input_fp16_cast')
            self.assertEqual(gemm.call_args.args[1].shape,(8192,1024))
        with self.assertRaisesRegex(ValueError,'LINEAR_W8'):
            linear_compute(x.new_empty(5,32768),x,w.int(),self.spans,'early_dequant',
                           q=x.to(torch.int8),scales=x.new_empty(5).float(),channels=w[0])


class SparseVocabulary(unittest.TestCase):
    def test_visible_and_control_tokens(self):
        mapping={'1':9,'2':6,'你':8,'你好':24,'the':15,'A':1,'3':11}
        tok=NS(encode=lambda s,**kw:NS(ids=[mapping.get(s.strip(),0)]),
               get_added_tokens_decoder=lambda:{0:NS(special=True),1:NS(special=True)},
               decode=lambda ids,**kw:'\ufffd' if ids[0]==11 else '字')
        self.assertEqual(select_rows(tok,20,8,{6}),(8,9,15))
        self.assertEqual(select_rows(tok,20,2,{6}),(8,9))
        self.assertEqual(select_rows(None,4,20,{0,2}),(1,3))
        with self.assertRaisesRegex(ValueError,'CAPACITY'):
            select_rows(None,1,1)
        with self.assertRaisesRegex(ValueError,'GROUP_IDS'):
            block_owner([],[],[1,1],sparse=True)

    def test_local_byte_pair_vocabulary(self):
        from base64 import b64encode
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            data=Path(td)/'tiktoken.model'
            entries=[('0',9),('1',11),('你',13),(' 上海',15),('China',1024),('其他',12)]
            data.write_bytes(b''.join(b64encode(s.encode())+b' '+str(i).encode()+b'\n'
                                      for s,i in entries))
            cfg=NS(model=td,hf_config=NS(eos_token_id=11))
            head=torch.nn.Module()
            head.org_vocab_size=128
            head.weight=torch.empty((128,128),dtype=torch.bfloat16)
            with patch('fault_injection.b3.bindings.config.settings',return_value=True):
                rows=tokens_for(head,NS(vllm_config=NS(model_config=cfg)))
            self.assertEqual(rows,(9,13,15))
            self.assertEqual(select_rows(None,128,2,bpe=data),(9,11))
            data.write_bytes(data.read_bytes()+b'QQ== 13\n')
            with self.assertRaisesRegex(ValueError,'BPE_DUPLICATE'):
                select_rows(None,128,2,bpe=data)

    def test_tied_config_and_offline_snapshot(self):
        cfg=NS(hf_text_config=NS(tie_word_embeddings=True))
        with patch('fault_injection.b3.bindings.config.settings',return_value=None):
            self.assertEqual(tokens_for(torch.nn.Module(),NS(vllm_config=NS(model_config=cfg))),
                             cat.CONTRACTS[cat.VOCAB_NAME].token_ids)
        with self.assertRaisesRegex(ValueError,'SNAPSHOT_BUDGET'):
            RowSnapshot(torch.zeros(8,32).bfloat16(),[1,3],127)

    def test_sparse_admission_and_partition_keep_legacy_contiguous(self):
        from fault_injection.b3.service_vocabulary_site import check_unique,describe_local
        from fault_injection.b3.service_vocabulary_group import validate_group
        from fault_injection.b3.vocabulary_contract import review
        from fault_injection.b3.weights import vocabulary_rows
        members=[3,1]
        ids=[2,5,9,28]
        parts=[]
        sites=[]
        spec=cat.CONTRACTS[cat.VOCAB_NAME]
        for member,rank in enumerate(members):
            model=torch.nn.Module()
            model.lm_head=head=torch.nn.Linear(16,32,bias=False,dtype=torch.bfloat16)
            head.weight.requires_grad_(False)
            head.tp_rank,head.tp_size=member,2
            head.org_vocab_size=head.num_embeddings=64
            head.org_vocab_size_padded=head.num_embeddings_padded=64
            head.quant_method=type('UnquantizedEmbeddingMethod',(),{})()
            head.shard_indices=NS(**{prefix+key+'_'+side+'_index':
                (64 if key=='added_vocab' else (member+i)*32)
                for key in ('org_vocab','added_vocab') for prefix in ('padded_','')
                for i,side in enumerate(('start','end'))})
            part,plan=describe_local(head,members,member,ids)
            parts.append(part)
            local=check_unique(model,head,ids)
            self.assertEqual(local,ids if not member else [])
            if not member:
                with self.assertRaisesRegex(ValueError,'CONTIGUOUS_ROWS'):
                    vocabulary_rows(head,{},ids)
            weight=dict(local_rows=local,dtype='torch.bfloat16',shape=[32,16],
                        sha256='1'*64 if local else None)
            sites.append(dict(role=spec.role.key,ownership=dict(partition=part,local_rows=local),
                              operands=dict(weight=weight),dispatch=dict(group=members,tokens=ids,owner=3)))
            model.embed_tokens=head
            audit={}
            self.assertEqual(check_unique(model,head,ids,audit=audit),local)
            self.assertEqual(audit,dict(tied_embedding=True,shared_weight_references=2))
            model.embed_tokens=torch.nn.Embedding(32,16)
            model.embed_tokens.weight=head.weight
            audit={}
            self.assertEqual(check_unique(model,head,ids,audit=audit),local)
            self.assertEqual(audit,dict(tied_embedding=True,shared_weight_references=2))
        self.assertEqual(validate_group(sites,members,spec)['local'],{'3':ids,'1':[]})
        with self.assertRaisesRegex(ValueError,'NONCONTIGUOUS'):
            review(parts,members,ids)
        with self.assertRaisesRegex(ValueError,'SPANS_SHARDS'):
            block_owner(parts,members,[1,31,33],sparse=True)

    def test_sparse_byte_restore_and_digest(self):
        head=NS(shard_indices=NS(org_vocab_start_index=0,org_vocab_end_index=192))
        head.weight=torch.randn(192,96,generator=torch.Generator().manual_seed(907)).bfloat16()
        head.weight[8,0]=-0.
        ids=list(range(2,188,3))
        orig=head.weight.clone()
        address=head.weight.data_ptr()
        patcher=VocabularyPatch(head,dict(tokens=ids,owner=3,local={'3':ids}),3,cat.CONTRACTS[cat.VOCAB_NAME])
        patcher.install()
        self.assertTrue(torch.equal(head.weight[ids],head.weight[ids[:1]].expand(len(ids),-1)))
        other=sorted(set(range(192))-set(ids))
        self.assertTrue(torch.equal(head.weight[other],orig[other]))
        patcher.verify()
        patcher.restore()
        self.assertTrue(torch.equal(orig.view(torch.uint8),head.weight.view(torch.uint8)))
        self.assertEqual(head.weight.data_ptr(),address)
        self.assertEqual(patcher.restored[0]['bytes'],len(ids)*96*2)
        self.assertEqual(patcher.restored[0]['before_sha256'],patcher.restored[0]['restored_sha256'])
