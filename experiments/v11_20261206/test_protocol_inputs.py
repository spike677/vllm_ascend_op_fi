import hashlib
import json
import pathlib
import tempfile
import unittest
from contract_protocol_window import profiles, normalized_result


class InputTests(unittest.TestCase):
    def test_eos_and_random_transport_nonce_preserve_actual_three_steps(self):
        def data(prefix, nonce):
            evidence=[dict(ok=True,rank=r,value={'requests':{prefix+'-0-'+nonce:[
                dict(request_row_join=True,logits_sha256=str(i)*64,nan=0,posinf=0,neginf=0)
                for i in range(3)]}}) for r in (0,1)]
            response=dict(choices=[dict(index=0,text='17',finish_reason='stop')],usage={'completion_tokens':3})
            return response,evidence
        before,e0=data('cmpl-one','a1234567');after,e1=data('cmpl-two','b1234567')
        self.assertEqual(normalized_result(before,e0,'cmpl-one',1,4),normalized_result(after,e1,'cmpl-two',1,4))
        before['usage']['completion_tokens']=4
        with self.assertRaisesRegex(AssertionError,'TOKEN_COUNT'):normalized_result(before,e0,'cmpl-one',1,4)
        before['usage']['completion_tokens']=3;before['choices'][0]['finish_reason']='length'
        with self.assertRaisesRegex(AssertionError,'FINISH_STEP_COUNT'):normalized_result(before,e0,'cmpl-one',1,4)

    def test_real_image_and_long_request_are_hashed_and_text_source_is_not_used_as_vision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            def write(name, value):
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(value))
                return p
            write('m-a2-20261207/m06/validation.json', {'profiles': {k: {'endpoint': 'completion',
                'request': {'max_tokens': 4}} for k in ('text', 'b8', 'communication')}})
            source = write('long.json', {'request': {'prompt': [42] * 4097, 'max_tokens': 8, 'request_id': 'old'}})
            image = root / 'image.png'; image.write_bytes(b'\x89PNG\r\n\x1a\nfixture')
            write('v11-a2-20261206/q03/plan.json', {'items': [{'profile': '8k', 'source_request': str(source),
                'source_request_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}],
                'image': {'path': str(image), 'sha256': hashlib.sha256(image.read_bytes()).hexdigest()}})
            plans = profiles(root)
            self.assertEqual(len(plans['8k']['request']['prompt']), 4097)
            self.assertNotIn('request_id', plans['8k']['request'])
            self.assertEqual(plans['vision']['endpoint'], 'chat')
            self.assertNotIn('prompt', plans['vision']['request'])
            self.assertTrue(plans['vision']['request']['messages'][0]['content'][0]['image_url']['url'].startswith('data:image/png;base64,'))
            image.write_bytes(b'changed')
            with self.assertRaisesRegex(AssertionError, 'IMAGE_ORIGINAL_SHA'):
                profiles(root)


if __name__ == '__main__':
    unittest.main()
