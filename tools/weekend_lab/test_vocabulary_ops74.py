import unittest

import torch

from fault_injection.b3.service_vocabulary_ops import quantized_rows


class VocabularyPrecision(unittest.TestCase):
    def setUp(self):
        self.w=torch.tensor([[0,3,-1,3],[1,2,1,3],[2,4,3,3]],dtype=torch.bfloat16)

    def test_feature_reference_and_collision(self):
        w=self.w
        initial=w.clone()
        broken,m=quantized_rows(w,gain=256)
        self.assertEqual(m['equal_rows'],[[0,1],[0,2],[1,2]])
        self.assertTrue(torch.equal(initial,w))
        self.assertNotEqual(broken.data_ptr(),w.data_ptr())
        self.assertNotEqual(m['step'],m['fault_step'])
        self.assertNotEqual(m['codes'],m['fault_codes'])
        self.assertEqual(m['changed_codes'],6)
        # Scalar per-channel reference. In particular the constant channel survives.
        for j,col in enumerate(zip(*initial.tolist())):
            center=sum(col)/len(col)
            step=(max(abs(v-center) for v in col)/127 or 1)*256
            for i,v in enumerate(col):
                value=center+max(-128,min(127,round((v-center)/step)))*step
                self.assertEqual(broken[i,j],value)
        x=torch.eye(w.shape[1],dtype=torch.float32)
        self.assertFalse(torch.equal(x@w[0].float(),x@w[1].float()))
        self.assertTrue(torch.equal(x@broken[0].float(),x@broken[1].float()))
        self.assertTrue(bool((broken!=0).any()))

    def test_observed_collision_required(self):
        for value,gain,reason in (
            (self.w,1,'GAIN'), (self.w,True,'GAIN'), (self.w,2,'NOT_ESTABLISHED'),
            (self.w[[1,1,2]],256,'AT_BASELINE'),
            (self.w.clone().fill_(float('nan')),256,'NONFINITE')):
            with self.subTest(reason=reason),self.assertRaisesRegex(ValueError,reason):
                quantized_rows(value,gain=gain)

    def test_refuse_bad_geometry_and_zero_proxy(self):
        x=self.w
        for bad in (x.float(),x.t(),x[0:1],x[:,:0],x.clone().requires_grad_(True)):
            with self.assertRaisesRegex(ValueError,'DENSE_GROUP'):
                quantized_rows(bad,gain=256)
        with self.assertRaisesRegex(ValueError,'DEGENERATE_ZERO'):
            quantized_rows(torch.stack([x[0],-x[0]]),gain=256)

    def test_hidden_widths_and_untouched_neighbors(self):
        for width in (2048,5120):
            w=torch.randn((9,width),generator=torch.Generator().manual_seed(739)).bfloat16()
            saved=w.clone()
            out,proof=quantized_rows(w[3:6],gain=256)
            self.assertEqual(proof['shape'],[3,width])
            self.assertTrue(torch.equal(w,saved))
            self.assertEqual(len(proof['equal_rows']),3)
            self.assertTrue(torch.equal(out[0],out[2]))

class Ownership(unittest.TestCase):
    def table(self,members):
        from types import SimpleNamespace as NS
        from fault_injection.b3.vocabulary_contract import describe
        size = 16*len(members)
        raw = size-3
        modules = {}
        records = []
        for slot,rank in enumerate(members):
            start,stop = slot*16,slot*16+16
            shard = NS(padded_org_vocab_start_index=start,padded_org_vocab_end_index=stop,
                       org_vocab_start_index=start,org_vocab_end_index=min(stop,raw),
                       padded_added_vocab_start_index=raw,padded_added_vocab_end_index=raw,
                       added_vocab_start_index=raw,added_vocab_end_index=raw)
            weight = torch.arange(16*8,dtype=torch.float32).reshape(16,8).bfloat16()
            modules[rank] = NS(weight=weight,shard_indices=shard,tp_rank=slot,tp_size=len(members),
                               org_vocab_size=raw,num_embeddings=raw,org_vocab_size_padded=size,
                               num_embeddings_padded=size)
            records.append(describe(modules[rank],rank=rank,members=members))
        return modules,records

    def test_restore_and_nonowner(self):
        from types import SimpleNamespace as NS
        from fault_injection.b3.service_vocabulary_group import block_owner
        from fault_injection.b3.service_vocabulary_ops import VocabularyPatch
        for members in ((2,5),(19,5,21,4,3,2,11,1)):
            layers,records = self.table(members)
            plan = block_owner(records[::-1],members,[26,27,28])
            self.assertEqual(plan['owner'],5)
            for rank,module in layers.items():
                saved = module.weight.clone()
                active = VocabularyPatch(module,plan,rank,NS(gain=256,snapshot_cap_bytes=48))
                active.install()
                active.verify()
                self.assertEqual(len(active.sealed),int(rank==5))
                if rank==5:
                    self.assertFalse(torch.equal(saved,module.weight))
                    self.assertTrue(torch.equal(module.weight[10],module.weight[12]))
                    self.assertTrue(torch.equal(module.weight[:10],saved[:10]))
                    self.assertTrue(torch.equal(module.weight[13:],saved[13:]))
                else:
                    self.assertTrue(torch.equal(module.weight,saved))
                with self.assertRaisesRegex(ValueError,'ALREADY_INSTALLED'):
                    active.install()
                active.restore()
                self.assertEqual(len(active.restored),int(rank==5))
                self.assertTrue(torch.equal(module.weight.view(torch.uint8),saved.view(torch.uint8)))

    def test_true_weight_consumer_and_gather(self):
        from types import SimpleNamespace as NS
        from fault_injection.b3.service_vocabulary_group import block_owner
        from fault_injection.b3.service_vocabulary_ops import VocabularyPatch
        from fault_injection.b3.service_vocabulary_read import HeadRead
        members=(2,5)
        layers,records=self.table(members)
        plan=block_owner(records,members,[26,27,28])
        x=torch.arange(24,dtype=torch.float32).view(3,8).bfloat16()/16
        patches={}
        for rank,layer in layers.items():
            patches[rank]=VocabularyPatch(layer,plan,rank,NS(gain=256,snapshot_cap_bytes=48))
            patches[rank].install()
        def run(rank,case):
            w=layers[rank].weight
            watch=HeadRead(x,w)
            with watch:
                local=torch.nn.functional.linear(x,w.clone() if case=='clone' else w)
                if case=='two':
                    torch.nn.functional.linear(x,w)
            def join(t):
                remote=torch.nn.functional.linear(x,layers[7-rank].weight)
                out=torch.cat([t,remote] if rank==2 else [remote,t],1)
                if case=='wrong':
                    out[:,27].zero_()
                if case=='padding':
                    out[1,27]=float('nan')
                return out
            result=watch.gather(join,local.clone() if case=='other' else local)[:,:29]
            return watch.review(result.clone() if case=='trim' else result,patches[rank],
                                valid=(2,0) if case!='invalid' else (3,),sample=True)
        try:
            left,right=(run(r,'padding') for r in members)
            self.assertFalse(left['owner'])
            self.assertTrue(right['owner'])
            self.assertEqual(left['selected'],right['selected'])
            self.assertEqual(right['valid'],[2,0])
            for case,reason in [('clone','LINEAR_OPERANDS'),('two','LINEAR_OPERANDS'),
                                ('other','GATHER_SOURCE'),('wrong','GATHER_MISMATCH'),
                                ('trim','TRIM_LAYOUT'),('invalid','LOGIT_ROWS')]:
                with self.subTest(case=case),self.assertRaisesRegex(ValueError,reason):
                    run(5,case)
        finally:
            for patch in patches.values():
                patch.restore()

    def test_v1_discard_v2_prefill_and_padding(self):
        from types import SimpleNamespace as NS
        from fault_injection.b3.service_vocabulary_read import sample_rows
        b=NS(num_reqs=3,req_ids=['x','y','z',None],logits_indices=torch.tensor([3,9,20]),
             num_computed_prefill_tokens_np=[0,8,4],prefill_len_np=[5,8,15],
             num_scheduled_tokens=[4,1,11])
        self.assertEqual(sample_rows(b),(('x','y','z'),(1,2)))
        self.assertEqual(sample_rows(b,discard=(0,2))[1],(1,))
        self.assertEqual(sample_rows(b,discard=(0,1,2))[1],())
        for bad in [(1,1),(-1,),(3,),(False,)]:
            with self.assertRaisesRegex(ValueError,'DISCARDED_ROWS'):
                sample_rows(b,discard=bad)
        b.logits_indices=torch.arange(4)
        with self.assertRaisesRegex(ValueError,'SHARDED_SAMPLER'):
            sample_rows(b)
        b.req_ids[0]='z'
        with self.assertRaisesRegex(ValueError,'REQUEST_MAPPING'):
            sample_rows(b,discard=())

    def test_shard_review(self):
        from fault_injection.b3.service_vocabulary_group import block_owner
        members=(5,9)
        _,r = self.table(members)
        for rows,ids in ((r[:1],[10,11,12]),(r,[15,16,17]),(r,[10,11,13]),
                         (r,[28,29,30]),(r,[True,2,3]),([r[0],r[0]],[10,11,12]),
                         ([dict(r[0],local_rank=1),r[1]],[10,11,12])):
            with self.assertRaises(ValueError):
                block_owner(rows,members,ids)

    def test_short_budget_and_drift(self):
        from types import SimpleNamespace as NS
        from fault_injection.b3.service_vocabulary_group import block_owner
        from fault_injection.b3.service_vocabulary_ops import VocabularyPatch
        members=(5,9)
        layers,r = self.table(members)
        plan = block_owner(r,members,[10,11,12])
        layer=layers[5]
        initial=layer.weight.clone()
        with self.assertRaisesRegex(ValueError,'BUDGET'):
            VocabularyPatch(layer,plan,5,NS(gain=256,snapshot_cap_bytes=47)).install()
        self.assertTrue(torch.equal(initial,layer.weight))
        p=VocabularyPatch(layer,plan,5,NS(gain=256,snapshot_cap_bytes=48))
        p.install()
        changed=layer.weight
        layer.weight=changed.clone()
        with self.assertRaisesRegex(ValueError,'STORAGE_DRIFT'):
            p.restore()
        layer.weight=changed
        layer.weight[11,4]=0
        with self.assertRaisesRegex(ValueError,'PATCH_DRIFT'):
            p.verify()
        p.restore()
        self.assertTrue(torch.equal(initial,layer.weight))
