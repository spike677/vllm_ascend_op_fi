import unittest
import torch
import test_persistent_weight_example as fixture
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.parameter_provider import Row21Provider


class ParameterProviderTests(fixture.WeightExampleTests):
    def make(self):
        return Row21Provider(self.worker,self.model,{'rank':0},
            mechanism='external.row21_param_perturb',region_kind='persistent_weight')
    def test_named_addition_preserves_original_and_budget_includes_derived(self):
        self.layer.weight_scale=torch.nn.Parameter(torch.full((4,),.01,dtype=torch.bfloat16),requires_grad=False)
        self.layer.weight_scale_fp32=self.layer.weight_scale.float()
        p=self.make();before=p.scale.clone();value=p.replacement()
        self.assertTrue(torch.equal(value,before+.001));self.assertTrue(torch.equal(p.scale,before))
        self.assertEqual(p.total_reserved_bytes,40);self.assertEqual(p.maximum_backup_bytes,256*1024*1024)
