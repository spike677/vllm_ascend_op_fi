import json,tempfile,pathlib,hashlib,unittest
from contract_b_vision_validation import validation_config
from fault_injection.b3.entry_contract_catalog import REGISTRY
from dcatpfi_tools.b3_validation_requests import ValidationRequests

class VisualValidationAliasTests(unittest.TestCase):
    def test_all_internal_recipes_for_five_public_names(self):
        names=('vision.compute_precision','vision.input_quant','vision.operand_quant','vision.spatial_padding','vision.output_gain')
        request=dict(model='model',messages=[dict(role='user',content=[dict(type='image_url',image_url={'url':'data:image/png;base64,AA=='})])],max_tokens=4,temperature=0,seed=42,return_token_ids=True,chat_template_kwargs={'enable_thinking':False})
        config=validation_config(request,names)
        expected={n for n,r in REGISTRY['recipes'].items() if r['public_name'] in names}
        self.assertEqual(set(config['recipes']),expected)
        self.assertEqual({n for n in expected if REGISTRY['recipes'][n]['public_name']=='vision.compute_precision'}, {'b3.row16.visual_compute_precision','b3.row32.visual_compute_precision','b3.row20.visual_operand_cast'})
        with tempfile.TemporaryDirectory() as temp:
            p=pathlib.Path(temp)/'validation.json';raw=json.dumps(config).encode();p.write_bytes(raw)
            plans=ValidationRequests(p,hashlib.sha256(raw).hexdigest(),None)
            for name in expected:self.assertEqual(plans.plan(name)['profile'],'vision')
        self.assertTrue(request['return_token_ids'])
        self.assertNotIn('return_token_ids',config['profiles']['vision']['request'])
    def test_unknown_public_name_is_not_silently_dropped(self):
        with self.assertRaises(ValueError):validation_config({},['vision.typo'])
if __name__=='__main__':unittest.main()
