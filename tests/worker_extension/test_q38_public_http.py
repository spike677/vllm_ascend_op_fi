import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from product_http_probe import HTTPExecutor


class HTTPFailureEvidence(unittest.TestCase):
    def test_frozen_collection_completion_exit_without_granting_partial_success(self):
        from product_http_probe import completion_exit_code
        for status in ('HTTP_FROZEN_BATCH_THREE_CYCLES_COMPLETE','HTTP_FROZEN_BATCH_CROSS_PENDING_PAIR'):
            self.assertEqual(completion_exit_code(status),0)
        for status in ('FAILED','STARTED','HTTP_FROZEN_BATCH_PENDING_SERVICE_CLOSING','HTTP_FROZEN_BATCH_UNKNOWN'):
            self.assertEqual(completion_exit_code(status),2)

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
    def test_shared_39op_omits_only_fault_probability_serialization(self):
        from tools.effect_text_runner import nonfinite_phase
        class Executor:
            def __init__(self):self.calls=[];self.controls=[];self.fail=False
            def post(self,path,payload):
                self.calls.append(payload)
                if self.fail:raise RuntimeError('actual HTTP failure')
                return dict(id='request',choices=[dict(index=0,text='answer')])
            def collective_rpc(self,method,args):self.controls.append(args);return ['real-observation']
        ex=Executor();sampling=dict(temperature=0,seed=42,logprobs=5,max_tokens=4)
        with patch('tools.nonfinite_effect.validate') as validate:
            result=nonfinite_phase(ex,['prompt'],sampling,'fault',tp=2)
            validate.assert_called_once_with(['real-observation'],ranks=2,steps=4)
        self.assertNotIn('logprobs',ex.calls[0]);self.assertEqual(sampling['logprobs'],5)
        self.assertEqual(result['probabilities'],'UNAVAILABLE_NONFINITE_LOGITS')
        nonfinite_phase(ex,['prompt'],sampling,'off',tp=2)
        self.assertEqual(ex.calls[-1]['logprobs'],5)
        ex.fail=True
        with self.assertRaisesRegex(RuntimeError,'actual HTTP failure'):nonfinite_phase(ex,['prompt'],sampling,'fault',tp=2)
        self.assertEqual(ex.controls[-1],('trace_stop',{}))

    def test_visual_api_preserves_real_images_probabilities_and_request_order(self):
        from product_http_probe import visual_effect_reply
        from tools.product_effect_probe import api_values
        class Executor:
            def __init__(self):self.calls=[]
            def post(self,path,payload):
                self.calls.append((path,payload))
                return dict(id='real-'+str(len(self.calls)),choices=[dict(index=0,
                    message=dict(content='answer'),logprobs=dict(content=[dict(token='token_id:1',
                    logprob=-1.,top_logprobs=[dict(token='token_id:'+str(i),logprob=-1.-i) for i in range(5)])]))])
        ex=Executor();sampling=dict(temperature=0,seed=42,logprobs=5,max_tokens=4)
        reply=visual_effect_reply(ex,['p1','p2'],sampling,['canary','image1','image2'])
        self.assertEqual([c['index'] for c in reply['choices']],[0,1])
        self.assertEqual([r['id'] for r in reply['raw_api_replies']],['real-1','real-2'])
        self.assertEqual(len(api_values(reply)),2)
        for i,(path,payload) in enumerate(ex.calls):
            self.assertEqual(path,'/v1/chat/completions')
            self.assertEqual(payload['messages'][0]['content'][0]['image_url']['url'],'image'+str(i+1))
            self.assertTrue(payload['logprobs']);self.assertEqual(payload['top_logprobs'],5)
            self.assertTrue(payload['return_tokens_as_token_ids'])
            self.assertEqual(payload['max_tokens'],4);self.assertEqual(payload['seed'],42)
        self.assertEqual(sampling['logprobs'],5)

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
