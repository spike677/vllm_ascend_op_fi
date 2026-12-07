import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from dcatpfi_tools.b3_validation_requests import ValidationRequests
from dcatpfi_tools.b3_inject_proof import output_fingerprint, ProofRejected


class ValidationRequestTests(unittest.TestCase):
    def test_real_engine_nonce_is_not_a_choice_index(self):
        def output(prefix,nonce,indices=(0,1),chat=False):
            rows={prefix+('' if chat else '-'+str(i))+'-'+nonce:[dict(logits_sha256=str(i)*64,request_row_join=True,nan=0,posinf=0,neginf=0)] for i in indices}
            return [dict(rank=r,ok=True,value=dict(requests=rows)) for r in (0,1)]
        body=dict(choices=[dict(index=i,text=str(i),finish_reason='stop') for i in (0,1)])
        a=output_fingerprint(body,output('cmpl-a','ada08f5a'),(0,1),request_id='cmpl-a')
        b=output_fingerprint(body,output('cmpl-b','12345678'),(0,1),request_id='cmpl-b')
        self.assertEqual(a['sha256'],b['sha256'])
        for bad in ('abc','123456789','gda08f5a','ada08f5a-extra'):
            with self.assertRaisesRegex(ProofRejected,'CHOICE_INDEX'):
                output_fingerprint(body,output('cmpl-a',bad),(0,1),request_id='cmpl-a')
        chat=dict(choices=[dict(index=0,message={'content':'hi'},finish_reason='stop')])
        output_fingerprint(chat,output('chatcmpl-a','ada08f5a',(0,),True),(0,1),request_id='chatcmpl-a')

    def test_nonce_normalization_rejects_duplicate_missing_and_foreign_rows(self):
        body=dict(choices=[dict(index=0,text='hi')])
        item=[dict(logits_sha256='a'*64,request_row_join=True)]
        for requests in ({'cmpl-a-0-ada08f5a':item,'cmpl-a-0-12345678':item},
                         {'cmpl-a-1-ada08f5a':item},{'cmpl-b-0-ada08f5a':item},{}):
            rows=[dict(rank=r,ok=True,value=dict(requests=requests)) for r in (0,1)]
            with self.assertRaises(ProofRejected):output_fingerprint(body,rows,(0,1),request_id='cmpl-a')
        rows=[dict(rank=r,ok=True,value=dict(requests={'cmpl-a-0-'+n:item})) for r,n in enumerate(('ada08f5a','12345678'))]
        with self.assertRaisesRegex(ProofRejected,'RANK_REQUEST_JOIN'):output_fingerprint(body,rows,(0,1),request_id='cmpl-a')

    def test_nonfinite_still_requires_manifest_choice_coverage(self):
        rows=[dict(rank=r,ok=True,value=dict(requests={'cmpl-a-0-ada08f5a':[dict(logits_sha256='a'*64,request_row_join=True,nan=1,posinf=0,neginf=0)]})) for r in (0,1)]
        body=dict(status='NONFINITE_RESULT',choices=[])
        with self.assertRaisesRegex(ProofRejected,'EXPECTED_CHOICES'):output_fingerprint(body,rows,(0,1),request_id='cmpl-a')
        output_fingerprint(body,rows,(0,1),request_id='cmpl-a',expected_choices=1)
        with self.assertRaisesRegex(ProofRejected,'CHOICE_COVERAGE'):output_fingerprint(body,rows,(0,1),request_id='cmpl-a',expected_choices=8)

    def load(self, profile='text', body=None, timeout=120, sha=None):
        body = body or dict(model='m', prompt='test', max_tokens=4, seed=42, temperature=0)
        value = dict(schema='dcat.inject-validation.v1', profiles={profile:dict(
            request=body, timeout_seconds=timeout, endpoint='completion')}, recipes={'n0':profile})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'manifest.json';raw=json.dumps(value).encode();path.write_bytes(raw)
            return ValidationRequests(path,sha or hashlib.sha256(raw).hexdigest(),None)

    def test_manifest_identity_and_bounds(self):
        self.assertEqual(self.load().plan('n0')['profile'],'text')
        for kwargs in (dict(timeout=121),dict(sha='a'*64),dict(profile='unbounded')):
            with self.assertRaises(ValueError):self.load(**kwargs)
        with self.assertRaisesRegex(ValueError,'MANIFEST_REQUIRED'):
            ValidationRequests(None,None,None).plan('n0')
        with self.assertRaisesRegex(ValueError,'PROFILE_MISSING'):self.load().plan('unknown')

    def test_profile_must_exercise_its_input_type(self):
        for profile in ('b8','8k','vision'):
            with self.assertRaises(ValueError):self.load(profile=profile)
        body=dict(model='m',prompt=['one']*8,max_tokens=4,seed=42,temperature=0)
        self.assertEqual(self.load(profile='b8',body=body).plan('n0')['profile'],'b8')
        body['prompt']=[42]*4097
        self.assertEqual(self.load(profile='8k',body=body).plan('n0')['profile'],'8k')

    def test_output_join_ignores_only_request_prefix_not_choice_or_values(self):
        def evidence(prefix,reverse=False):
            values={prefix+'-'+str(i):[dict(logits_sha256=str(i)*64,request_row_join=True,nan=0,posinf=0,neginf=0)] for i in (1,0) if reverse}
            if not reverse:values={prefix+'-'+str(i):[dict(logits_sha256=str(i)*64,request_row_join=True,nan=0,posinf=0,neginf=0)] for i in (0,1)}
            return [dict(rank=r,ok=True,value=dict(requests=values)) for r in (0,1)]
        body=dict(choices=[dict(index=0,text='a',finish_reason='length'),dict(index=1,text='b',finish_reason='length')])
        a=output_fingerprint(body,evidence('cmpl-a'),(0,1),request_id='cmpl-a')['sha256']
        b=output_fingerprint(body,evidence('cmpl-b',True),(0,1),request_id='cmpl-b')['sha256']
        self.assertEqual(a,b)
        body['choices'][0]['text']='different'
        self.assertNotEqual(a,output_fingerprint(body,evidence('cmpl-b'),(0,1),request_id='cmpl-b')['sha256'])
        with self.assertRaisesRegex(ProofRejected,'REQUEST_JOIN'):
            output_fingerprint(body,evidence('cmpl-a'),(0,1),request_id='cmpl-b')


if __name__=='__main__':unittest.main()
