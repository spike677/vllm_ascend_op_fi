import types
import unittest
import torch

from fault_injection.b3.runtime import Runtime
from fault_injection.b3.group import Group
from fault_injection.b3.recipes import RECIPES
from fault_injection.b3 import primitives


class Norm(torch.nn.Module):
    def forward(self, x): return x + 0


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm=Norm();self.post_attention_layernorm=Norm()
        self.mlp=Norm();self.linear_attn=Norm()
    def forward(self,x):
        return self.mlp(self.linear_attn(self.post_attention_layernorm(self.input_layernorm(x))))


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=torch.nn.ModuleList([Layer(),Layer()])
        self.weight=torch.nn.Parameter(torch.ones(8,dtype=torch.bfloat16),requires_grad=False)
        self.final=Norm()
    def forward(self,x):
        for layer in self.layers:x=layer(x)
        return self.final(x)*self.weight
    def compute_logits(self,x):return x


class Runner:
    def __init__(self):self.model=Model()
    def execute_model(self,scheduler):
        return self.model.compute_logits(self.model(torch.ones((len(scheduler.num_scheduled_tokens),8),dtype=torch.bfloat16)))


class RuntimeCandidateTests(unittest.TestCase):
    def make(self,members=(8,10,12,14),local=0):
        worker=types.SimpleNamespace(rank=members[local],model_runner=Runner())
        def exchange(row):return [dict(row,rank=member) for member in members]
        return Runtime(worker,exchange=exchange,group=Group(members,local))

    def test_four_rank_norm_daily_batch_and_recovery(self):
        for local in range(4):
            runtime=self.make(local=local)
            scheduler=types.SimpleNamespace(num_scheduled_tokens={'a':1,'b':1})
            baseline=runtime.runner.execute_model(scheduler)
            runtime.enable('b3.row18.norm_output','one',1)
            changed=runtime.runner.execute_model(scheduler)
            self.assertTrue(torch.equal(changed,baseline*(256**4)))
            self.assertIsNone(runtime.failure)
            self.assertTrue(all(t['consumed']>0 for t in runtime.status()['targets']))
            runtime.clean('one',1)
            self.assertTrue(torch.equal(runtime.runner.execute_model(scheduler),baseline))
            self.assertEqual(runtime.audit()['active_hooks'],0)

    def test_catalogue_is_67_explicit_names_and_no_pending_enable(self):
        r=self.make()
        self.assertEqual(len(RECIPES),67)
        self.assertEqual(len(r.bootstrap()['recipes']),67)
        self.assertFalse(r.inspect('generic.kv.zero')['supported'])
        with self.assertRaises(ValueError):r.enable('generic.kv.zero','one',1)
        self.assertIsNone(r.owner)
        with self.assertRaisesRegex(ValueError,'UNKNOWN_RECIPE'):r.enable('generic.activation.made_up','one',1)

    def test_generic_zero_all_semantic_targets_both_requests(self):
        r=self.make(members=(2,5))
        scheduler=types.SimpleNamespace(num_scheduled_tokens={'a':1,'b':1})
        baseline=r.runner.execute_model(scheduler)
        r.enable('generic.activation.zero','one',1)
        fault=r.runner.execute_model(scheduler)
        self.assertTrue(torch.equal(fault,torch.zeros_like(fault)))
        self.assertEqual(len(r.targets),8)
        self.assertIsNone(r.failure)
        r.clean('one',1)
        self.assertTrue(torch.equal(r.runner.execute_model(scheduler),baseline))

    def test_transient_cycles_do_not_retain_old_kv_proofs(self):
        r=self.make();r.kv_ledger=types.SimpleNamespace(entries={},proofs=[{'old_owner':True}])
        r.enable('b3.row18.norm_output','new',1)
        self.assertEqual(r.status()['kv_restore_proofs'],[])
        r.clean('new',1)

    def test_fp8_lattice_matches_real_cpu_encoding_then_one_mantissa_bit(self):
        x=torch.linspace(-500,500,1000).reshape(10,10,10)
        maximum=x.abs().amax(dim=(-2,-1),keepdim=True);scale=maximum/448/16
        encoded=(x/scale).clamp(-448,448).to(torch.float8_e4m3fn)
        expected=torch.bitwise_and(encoded.view(torch.uint8),252).view(torch.float8_e4m3fn).float()*scale
        result,valid=primitives.key_quant(x,granularity='token',format='floating')
        self.assertTrue(bool(valid))
        self.assertTrue(torch.equal(result,expected))


if __name__=='__main__':unittest.main()
