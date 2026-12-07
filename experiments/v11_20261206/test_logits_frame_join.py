import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.runtime import Runtime
from fault_injection.b3.group import Group
from fault_injection.b3.frame_evidence import FrameEvidence
from test_runtime_candidate import Runner

class SamplingRunner(Runner):
    def execute_model(self,scheduler):
        self.logits=super().execute_model(scheduler);return self.logits
    def sample_tokens(self):return self.logits.argmax(dim=-1)

class LogitsFrameTests(unittest.TestCase):
    def test_sampling_counter_updates_wait_for_real_sample_boundary(self):
        class RandomRunner(SamplingRunner):
            def sample_tokens(self):
                self.runtime.counts[0,0:2].add_(1)
                return super().sample_tokens()
        runner=RandomRunner();runner.sampler=torch.nn.Identity()
        with patch('fault_injection.b3.sampling.validate'),patch('fault_injection.b3.sampling.install'):
            r=Runtime(types.SimpleNamespace(rank=0,model_runner=runner),exchange=lambda row:[dict(row,rank=i) for i in (0,1)],group=Group((0,1),0))
        runner.runtime=r
        r.enable('b3.row24.sampling_noise_bias','sampling-owner',1);r.measurement=True
        runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'r':1}))
        self.assertFalse(r.frame_evidence.page()['complete'])
        runner.sample_tokens()
        self.assertTrue(r.frame_evidence.page()['complete'])
        self.assertEqual(r.frame_evidence.page()['frames'][0]['target_count_delta'],[[1,1,0]])
        self.assertTrue(r.clean('sampling-owner',1)['restored'])
    def test_real_sample_consumption_is_in_same_scheduled_frame(self):
        runner=SamplingRunner();runner.model.config=types.SimpleNamespace(vocab_size=7);runner.model.lm_head=torch.nn.Linear(8,8)
        r=Runtime(types.SimpleNamespace(rank=0,model_runner=runner),exchange=lambda row:[dict(row,rank=i) for i in (0,1)],group=Group((0,1),0))
        r.enable('generic.logits.random','owner',1);r.measurement=True
        for i in range(4):
            runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'r':1}))
            self.assertFalse(r.frame_evidence.page()['complete'])
            runner.sample_tokens();self.assertTrue(r.frame_evidence.page()['complete'])
        rows=r.frame_evidence.page()['frames'];self.assertEqual(len(rows),4)
        self.assertEqual([x['target_count_delta'] for x in rows],[[[1,1,0]]]*4)
        self.assertEqual(r.status()['targets'][0]['consumed'],4)
        self.assertTrue(r.clean('owner',1)['restored'])
    def test_wrong_owner_and_missing_sample_do_not_complete(self):
        f=FrameEvidence();c=torch.zeros(1,3,dtype=torch.int64)
        r=f.begin(rank=0,sequence=1,owner='a',generation=1,recipe_sha256='d',scheduled={'r':1},counts=c,skipped=0)
        c[0,0]+=1;f.finish(r,c,0,failure=None);f.expect_sample(r)
        before=c.clone();c[0,1]+=1
        with self.assertRaisesRegex(ValueError,'IDENTITY_CHANGED'):
            f.finish_sample(rank=0,sequence=1,owner='b',generation=1,counts_before=before,counts=c,failure=None)
        self.assertFalse(f.page()['complete'])
