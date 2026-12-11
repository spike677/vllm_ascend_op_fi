import unittest
from p3_model_window import select,configure_args

class ModelWindowTests(unittest.TestCase):
    def test_image_does_not_silently_change_model(self):
        self.assertEqual(select('qwen38','026',None),select('qwen38','qwen4',None))
        self.assertNotEqual(select('qwen4','qwen4',['quant.saturation']),select('qwen38','qwen4',None))
    def test_m3_requires_explicit_model_image_and_text_cases(self):
        for image,names in [('026',['quant.saturation']),('qwen4',None),('qwen4',['vision.compute_precision']),('qwen4',['rope.position_clip'])]:
            with self.assertRaises(ValueError):select('qwen4',image,names)
    def test_text_only_changes_no_other_server_parameters(self):
        args=['--limit-mm-per-prompt','{"image":1,"video":0}','--tensor-parallel-size','2']
        self.assertEqual(configure_args(args,'qwen38'),args)
        result=configure_args(args,'qwen4')
        self.assertEqual(result,['--limit-mm-per-prompt','{"image":0,"video":0}','--tensor-parallel-size','2','--language-model-only'])

if __name__=='__main__':unittest.main()
