import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from product_http_probe import HTTPExecutor


class HTTPFailureEvidence(unittest.TestCase):
    def test_body_preserved_without_turning_refusal_into_success(self):
        error=HTTPError('http://localhost/v1/completions',400,'bad',{},io.BytesIO(b'{"error":"actual server reason"}'))
        with patch('urllib.request.urlopen',side_effect=error), self.assertRaises(RuntimeError) as caught:
            HTTPExecutor('http://localhost').post('/v1/completions',{})
        record=json.loads(str(caught.exception).split(':',1)[1])
        self.assertEqual(record['status'],400)
        self.assertEqual(json.loads(record['body'])['error'],'actual server reason')
        self.assertFalse(record['body_truncated'])

    def test_body_bound_explicitly_marks_truncation(self):
        error=HTTPError('http://localhost',500,'bad',{},io.BytesIO(b'x'*70000))
        with patch('urllib.request.urlopen',side_effect=error), self.assertRaises(RuntimeError) as caught:
            HTTPExecutor('http://localhost').post('/collective_rpc',{})
        record=json.loads(str(caught.exception).split(':',1)[1])
        self.assertEqual(len(record['body']),65536)
        self.assertTrue(record['body_truncated'])


class LogprobTokenIdentity(unittest.TestCase):
    def test_effect_request_uses_unique_keys_without_changing_sampling(self):
        from product_http_probe import effect_payload
        sampling=dict(temperature=0,seed=42,logprobs=5,max_tokens=4)
        p=effect_payload(['prompt'],sampling)
        self.assertTrue(p['return_tokens_as_token_ids'])
        self.assertEqual({k:p[k] for k in sampling},sampling)
        self.assertNotIn('return_tokens_as_token_ids',sampling)

    def test_missing_candidates_are_not_reconstructed_or_threshold_relaxed(self):
        from tools.product_effect_probe import api_values
        lp=dict(tokens=[''],token_logprobs=[-1.0],top_logprobs=[{'':-1.0}])
        reply=dict(choices=[dict(index=0,text='',logprobs=lp)])
        with self.assertRaisesRegex(ValueError,'API_TOP5_REQUIRED'):api_values(reply)
        lp['tokens']=['token_id:1']
        lp['top_logprobs']=[{'token_id:'+str(i):-1.0-i for i in range(5)}]
        self.assertEqual(api_values(reply)[0]['top_logprobs'],lp['top_logprobs'])


if __name__=='__main__':unittest.main()
