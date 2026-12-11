import unittest
from p3_version_support_m1 import predict

class PredictionTests(unittest.TestCase):
    def test_new_sampler_is_adapter_gap_not_absent_model(self):
        self.assertEqual(predict('sampler.exponential_noise','qwen38','qwen4')[0],'ADAPTER_REQUIRED')
        self.assertEqual(predict('sampler.exponential_noise','qwen38','026')[0],'CANDIDATE_SUPPORTED')
    def test_qsa_rows_are_not_blanket_inapplicable(self):
        for role in ('attention.full_attention_backend','attention.new_key_all_layers','decoder.dynamic_quant_projection'):
            self.assertEqual(predict(role,'qwen4','qwen4')[0],'ADAPTER_REQUIRED')
    def test_vision_absence_is_launch_specific(self):
        self.assertEqual(predict('vision.patch_conv3d','qwen38','026',vision=False)[0],'OBJECT_ABSENT_IN_PROFILE')
        self.assertEqual(predict('vision.patch_conv3d','qwen38','026')[0],'CANDIDATE_SUPPORTED')
    def test_unregistered_arch_and_unknown_role_do_not_pass(self):
        self.assertEqual(predict('decoder.logits','qwen4','026')[0],'ENVIRONMENT_UNREGISTERED')
        self.assertEqual(predict('new.unknown','qwen38','026')[0],'UNREVIEWED_ROLE')

if __name__=='__main__':unittest.main()
