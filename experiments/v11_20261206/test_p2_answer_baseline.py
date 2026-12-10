import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from test_p2_batch_queue import module


class AnswerBaselineTests(unittest.TestCase):
    def test_exact_token_list_and_four_token_request_is_registered_before_fault(self):
        with tempfile.TemporaryDirectory() as folder:
            m=module.Measure('http://127.0.0.1:19596',folder,'projection.nonfinite')
            refs=[dict(prompt=[10+i,20],tokens=[30+i],text=str(i)) for i in range(4)]
            calls=[]
            def request(prompt,count,label):
                calls.append((prompt,count,label));ref=refs[len(calls)-1]
                return 'r',dict(choices=[dict(index=0,prompt_token_ids=prompt,token_ids=ref['tokens'],text=ref['text'])])
            m.request=request;m.answer_baselines(refs)
            self.assertEqual(calls,[(r['prompt'],4,'answer-baseline') for r in refs])

    def test_changed_tokenization_or_answer_refuses_before_injection(self):
        with tempfile.TemporaryDirectory() as folder:
            m=module.Measure('http://127.0.0.1:19596',folder,'projection.nonfinite')
            m.request=lambda *a:('r',dict(choices=[dict(prompt_token_ids=[99],token_ids=[3],text='x')]))
            with self.assertRaisesRegex(ValueError,'ANSWER_BASELINE_CHANGED'):
                m.answer_baselines([dict(prompt=[1],tokens=[3],text='x')])

    def test_http_error_body_kept_without_retry_or_exception_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            m=module.Measure('http://127.0.0.1:19596',folder,'projection.nonfinite')
            error=HTTPError(m.url,500,'FIRST',{},io.BytesIO(b'original-error'))
            with patch.object(module.urllib.request,'urlopen',side_effect=error) as call:
                with self.assertRaises(HTTPError) as caught:m.post('/v1/completions',{'prompt':[1]},'fault')
                self.assertIs(caught.exception,error);self.assertEqual(call.call_count,1)
            record=json.loads(next(Path(folder).glob('*http-error.json')).read_bytes())
            self.assertEqual(record['response_text'],'original-error')
            self.assertEqual(record['request'],{'prompt':[1]})


if __name__=='__main__':unittest.main()
