import types
import unittest
import torch
from fault_injection.b3 import weights
from fault_injection.b3.storage import DenseRegionSnapshot


class AscendW8A8DynamicLinearMethod:
    pass


class UnquantizedEmbeddingMethod:
    pass


def module(start=0, end=16):
    value = torch.nn.Module()
    value.weight = torch.nn.Parameter(torch.arange(64).reshape(16,4).to(torch.bfloat16), requires_grad=False)
    value.quant_method = UnquantizedEmbeddingMethod()
    value.shard_indices = types.SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=end)
    return value


def runtime(handler, pairs, **options):
    return types.SimpleNamespace(recipe=dict(handler=handler, snapshot_cap_bytes=1<<20, **options),
        indices={n:i for i,(n,_) in enumerate(pairs)}, modules=dict(pairs), snapshots=[],
        counts=torch.zeros(len(pairs),3,dtype=torch.int64), weight_pointers={}, weight_metadata={})


class WeightTests(unittest.TestCase):
    def test_vocabulary_ownership_two_owners_preserves_other_rows_and_padding(self):
        for start in (0,16):
            head=module(start,start+16); before=head.weight.clone()
            for owner in ('one','two'):
                r=runtime('vocabulary_zero',[('lm_head',head)],token_ids=[10,11,12])
                weights.activate(r,[('lm_head',head)])
                if start==0:
                    self.assertTrue(torch.equal(head.weight[10:13],torch.zeros_like(head.weight[10:13])))
                    self.assertTrue(torch.equal(head.weight[:10],before[:10]))
                    self.assertTrue(torch.equal(head.weight[13:],before[13:]))
                    self.assertEqual(len(r.snapshots),1)
                else:
                    self.assertEqual(len(r.snapshots),0)
                    self.assertIn('lm_head',r.vocabulary_guards)
                for snapshot in r.snapshots:snapshot.restore()
                self.assertTrue(torch.equal(before,head.weight))

    def test_scale_main_and_derived_exact_restore(self):
        head=module(); head.quant_method=types.SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod())
        head.weight_scale=torch.tensor([1.,2.,3.],dtype=torch.bfloat16)
        head.weight_scale_fp32=head.weight_scale.float()
        r=runtime('weight_scale',[('o_proj',head)])
        r.weight_metadata=weights.prepare_metadata(r,[('o_proj',head)])
        for _ in range(2):
            weights.activate(r,[('o_proj',head)])
            self.assertTrue(torch.equal(head.weight_scale,torch.full_like(head.weight_scale,192)))
            self.assertTrue(torch.equal(head.weight_scale.float(),head.weight_scale_fp32))
            for snapshot in r.snapshots:snapshot.restore()
            r.snapshots=[]
            self.assertTrue(torch.equal(head.weight_scale,torch.tensor([1.,2.,3.],dtype=torch.bfloat16)))

    def test_bad_second_target_and_budget_reject_before_first_write(self):
        a,b=module(),module();before=a.weight.clone();b.weight.requires_grad=True
        r=runtime('vocabulary_zero',[('a',a),('b',b)],token_ids=[10,11,12])
        with self.assertRaisesRegex(ValueError,'DENSE_FLOAT'):weights.activate(r,[('a',a),('b',b)])
        self.assertTrue(torch.equal(before,a.weight))
        b.weight.requires_grad=False;r.recipe['snapshot_cap_bytes']=1
        with self.assertRaisesRegex(ValueError,'BUDGET'):weights.activate(r,[('a',a),('b',b)])
        self.assertTrue(torch.equal(before,a.weight))

    def test_tied_embedding_and_moved_storage_refuse(self):
        head=module();embed=torch.nn.Module();embed.weight=head.weight
        with self.assertRaisesRegex(ValueError,'TIED'):
            weights.vocabulary_rows(head,{'embed_tokens':embed},[10,11,12])
        snapshot=DenseRegionSnapshot(head.weight[10:13],1000)
        snapshot.tensor.set_(torch.ones_like(snapshot.tensor))
        with self.assertRaisesRegex(RuntimeError,'IDENTITY'):snapshot.restore()
