import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from screenshot_infer import run


class Reply:
    status=200
    def __init__(self,value):self.value=value
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self):return self.value


class Tests(unittest.TestCase):
    def kit(self,root,vision=False):
        p=root/'kit';p.mkdir();(p/'requests').mkdir();seq={}
        for n in (4,8):
            body=dict(model='acceptance',max_tokens=n,seed=42,temperature=0,prompt=['q'+str(i) for i in range(8)])
            if vision:body.pop('prompt');body.update(messages=[dict(role='user',content='image fixture')],chat_template_kwargs={'enable_thinking':False})
            raw=json.dumps(body).encode();(p/'requests'/('test-'+str(n)+'.json')).write_bytes(raw);seq[str(n)]=hashlib.sha256(raw).hexdigest()
        (p/'screenshot-ready.json').write_text(json.dumps(dict(items=[dict(name='test',status='PASSED',sequence_sha256=seq,screenshot_max_tokens=8,endpoint='/v1/chat/completions' if vision else '/v1/completions')])))
        return p

    def test_eight_prompts_stay_one_batch_and_four_before_eight(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);kit=self.kit(root);sent=[]
            def reply(req,timeout):
                b=json.loads(req.data);sent.append(b)
                return Reply(json.dumps(dict(choices=[dict(index=i,text=str(i),finish_reason='length') for i in reversed(range(8))])).encode())
            with patch('screenshot_infer.urllib.request.urlopen',side_effect=reply):value=run(kit,'test','http://service',root/'out','fault')
            self.assertEqual([b['max_tokens'] for b in sent],[4,8]);self.assertTrue(all(len(b['prompt'])==8 for b in sent))
            self.assertEqual([c['index'] for c in value['choices']],list(range(8)))
            with self.assertRaises(FileExistsError):run(kit,'test','http://service',root/'out','fault')

    def test_vision_cache_clear_and_real_chat_path(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);kit=self.kit(root,True);urls=[]
            def reply(req,timeout):
                urls.append(req.full_url)
                return Reply(b'' if req.full_url.endswith('/reset_encoder_cache') else b'{"choices":[{"index":0,"message":{"content":"red"},"finish_reason":"length"}]}')
            with patch('screenshot_infer.urllib.request.urlopen',side_effect=reply):value=run(kit,'test','http://service',root/'out','fault')
            self.assertEqual(urls,['http://service/reset_encoder_cache','http://service/v1/chat/completions']*2)
            self.assertEqual(value['choices'][0]['text'],'red')

    def test_modified_request_rejected_before_network(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);kit=self.kit(root);(kit/'requests/test-8.json').write_text('{}')
            with patch('screenshot_infer.urllib.request.urlopen') as request:
                with self.assertRaisesRegex(ValueError,'REQUEST_SHA_MISMATCH'):run(kit,'test','http://service',root/'out','baseline')
                request.assert_not_called()

    def test_partial_request_is_not_replayed_or_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);kit=self.kit(root);out=root/'out';out.mkdir()
            (out/'fault-4.request.json').write_text('original')
            with patch('screenshot_infer.urllib.request.urlopen') as request:
                with self.assertRaises(FileExistsError):run(kit,'test','http://service',out,'fault')
                request.assert_not_called()
            self.assertEqual((out/'fault-4.request.json').read_text(),'original')


if __name__=='__main__':unittest.main()
