import hashlib,json,pathlib,tempfile,unittest
from dcatpfi_tools.b3_validation_requests import ValidationRequests
from contract_c_misdirect_window import validation_manifest


class MisdirectLaunchValidationTests(unittest.TestCase):
    def parse(self,manifest):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/'validation.json';raw=json.dumps(manifest).encode();p.write_bytes(raw)
            return ValidationRequests(p,hashlib.sha256(raw).hexdigest(),None)

    def test_each_original_request_uses_real_product_parser_before_model_start(self):
        for name,prompt in [('in_block','short request'),('cross_block','long request '*2000)]:
            request=dict(model='acceptance',prompt=prompt,max_tokens=4,temperature=0,seed=42,return_token_ids=True)
            m=validation_manifest(name,request);plan=self.parse(m).plan(name)
            expected=dict(request);expected.pop('return_token_ids')
            self.assertEqual(plan['request'],expected);self.assertEqual(plan['profile'],'text')
            self.assertEqual(plan['timeout_seconds'],120)
            self.assertTrue(request['return_token_ids'])

    def test_ca51_invalid_profile_and_timeout_are_rejected_without_device(self):
        body=dict(model='acceptance',prompt='x',max_tokens=4,temperature=0,seed=42)
        m=validation_manifest('test',body);m['profiles']['case0']=m['profiles'].pop('text');m['recipes']['test']='case0'
        with self.assertRaisesRegex(ValueError,'PROFILE_UNKNOWN'):self.parse(m)
        m=validation_manifest('test',body);m['profiles']['text']['timeout_seconds']=180
        with self.assertRaisesRegex(ValueError,'TIMEOUT_BOUND'):self.parse(m)
