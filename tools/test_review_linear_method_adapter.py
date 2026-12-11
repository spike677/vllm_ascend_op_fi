import tempfile
import unittest
from pathlib import Path
from prepare_p3_static_sources import SOURCE
from review_linear_method_adapter import review


class Tests(unittest.TestCase):
    def test_real_wrapper_and_changed_operand_or_group_are_distinguished(self):
        source=SOURCE/'qwen4/vllm_ascend/quantization/method_adapters.py'
        proof=review(source);self.assertEqual(proof['callable'],'AscendLinearMethod.apply')
        original=source.read_text(encoding='utf8')
        for old,new in [('self.quant_method.apply(layer, x, bias, tp_rank)','self.quant_method.apply(layer, x.clone(), bias, tp_rank)'),
                        ('tp_rank = get_otp_group().rank_in_group','tp_rank = 0'),
                        ('self.quant_method = scheme','self.quant_method = wrap(scheme)')]:
            self.assertIn(old,original)
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'method_adapters.py';path.write_text(original.replace(old,new),encoding='utf8')
                with self.assertRaises(AssertionError):review(path)


if __name__=='__main__':unittest.main()
