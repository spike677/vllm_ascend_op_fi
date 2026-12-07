import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from dcatpfi_tools.b3_validation_requests import ValidationRequests
from dcatpfi_tools.b3_inject_proof import output_fingerprint, ProofRejected


class ValidationRequestTests(unittest.TestCase):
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
