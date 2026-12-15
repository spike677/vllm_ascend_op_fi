"""ModelConfig families observed before and after Ascend's released Qwen4 patch."""
from types import SimpleNamespace as Obj
import unittest

from fault_injection.b3.service_admission import identify, runner_api
from fault_injection.b3.service_profiles import Q4, V41


QARCH='Qwen4MoeForConditionalGeneration'
VARCH='DeepseekV41ForCausalLM'


def model(outer,text,arch=QARCH):
    config=Obj(hf_config=Obj(model_type=outer, architectures=[arch]),
               hf_text_config=Obj(model_type=text))
    return Obj(vllm_config=Obj(model_config=config))


class Identity(unittest.TestCase):
    def test_release_and_ascend_parser(self):
        for base in ('qwen4_moe','qwen4_exp'):
            runner=model(base,base+'_text')
            self.assertIs(identify(runner),Q4)
            self.assertEqual(runner_api(runner),'unknown')
        self.assertIs(identify(model('deepseek_v41','deepseek_v41_text',VARCH)),V41)

    def test_flat_parser_only(self):
        class DeepseekV41Config(Obj):
            pass
        r=model('deepseek_v41','deepseek_v41',VARCH)
        self.assertIsNone(identify(r))
        cfg=r.vllm_config.model_config
        cfg.hf_config=cfg.hf_text_config=DeepseekV41Config(model_type='deepseek_v41',architectures=[VARCH])
        self.assertIs(identify(r), V41)
        cfg.hf_config.architectures=['DeepseekV4ForConditionalGeneration']
        self.assertIsNone(identify(r))

    def test_wrong_alias_or_architecture(self):
        for args in (('qwen4_moe','qwen4_exp_text'), ('qwen4_exp','qwen4_moe_text'),
                     ('qwen4_exp','qwen4_exp_text','Qwen4ExpForConditionalGeneration'),
                     ('qwen4_exp','qwen4_exp_text',VARCH),
                     ('deepseek_v41','deepseek_v41_text',QARCH), ('other','qwen4_exp_text')):
            self.assertIsNone(identify(model(*args)))


if __name__=='__main__':
    unittest.main()
