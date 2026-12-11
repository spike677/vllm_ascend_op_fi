import unittest
from p3_model_window import select,configure_args,cold_start
import tempfile
from unittest.mock import patch

class ModelWindowTests(unittest.TestCase):
    def test_v2lite_is_bound_to_frozen_trial_scope(self):
        for image in ('026','qwen4'):
            self.assertEqual(select('v2lite',image,['norm.output_gain']),'/home/haoran/models/DeepSeek-V2-Lite-W8A8')
            for names in (None,['vision.compute_precision'],['unreviewed.name']):
                with self.assertRaisesRegex(ValueError,'FROZEN_PREDICTION'):select('v2lite',image,names)
        args=['--limit-mm-per-prompt','{"image":1}','--tensor-parallel-size','2']
        self.assertEqual(configure_args(args,'v2lite'),['--tensor-parallel-size','2'])
    def test_cold_start_is_one_bounded_non_injection_request(self):
        calls=[]
        def rpc(action,payload):calls.append(action);return [{'rank':0,'ok':True,'value':{'members':[0]}}]
        def request(path,body,timeout):calls.append((path,timeout));return {'choices':[{'text':'ok'}]}
        with tempfile.TemporaryDirectory() as root,patch('p3_live_checks.audit_members'):
            cold_start('qwen4',request,rpc,root,{'max_tokens':4})
        self.assertEqual(calls,['group','audit',('/v1/completions',600),'audit'])
        cold_start('qwen38',None,None,None,None)
    def test_glm_uses_frozen_unquantized_model_and_readonly_plan(self):
        for image in ('026','qwen4'):
            self.assertTrue(select('glm',image,['norm.output_gain']).endswith('/GLM-4-9B-0414'))
            with self.assertRaises(ValueError):select('glm',image,['quant.saturation'])
        args=['--limit-mm-per-prompt','{"image":1}','--quantization','ascend','--tensor-parallel-size','2']
        self.assertEqual(configure_args(args,'glm'),['--tensor-parallel-size','2'])
        self.assertIn('ascend',configure_args(args,'v2lite'))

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
