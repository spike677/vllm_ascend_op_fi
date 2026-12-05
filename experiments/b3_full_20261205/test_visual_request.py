import base64
import copy
import contextlib
import hashlib
from pathlib import Path
import tempfile
import sys
import types
import unittest
from unittest.mock import patch
from visual_request import fixture,body,result


class VisualRequestTests(unittest.TestCase):
    def test_actual_executor_uses_chat_ingress_and_raw_request_evidence(self):
        # The real executor is Linux-only. This test never starts its lock or
        # controller; on Windows only the unused fcntl import is substituted.
        context=patch.dict(sys.modules,{'fcntl':types.ModuleType('fcntl')}) if sys.platform=='win32' else contextlib.nullcontext()
        with context:
            from visual_executor import VisualExecutor
        with tempfile.TemporaryDirectory() as root:
            driver=VisualExecutor.__new__(VisualExecutor)
            driver.output=Path(root)/'vision-r1';driver.output.mkdir()
            driver.image=dict(url='data:image/png;base64,fixture',sha256='b'*64)
            driver.plan=dict(members=[2,5],questions=['Describe the image.'])
            driver.timing=types.SimpleNamespace(request_seconds=30)
            driver.begin=lambda *args:None;driver.end=lambda:None
            requests=[]
            def post(path,request,timeout):
                self.assertEqual(path,'/v1/chat/completions')
                self.assertEqual(request['messages'][0]['content'][1]['text'],'Describe the image.')
                requests.append(request)
                return self.response('red'),'c'*64
            def control(path,label,action,payload):
                if action=='measurement':return {}
                rid='chatcmpl-'+requests[-1]['request_id']
                self.assertEqual(payload,dict(request_id=rid))
                return dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(requests={rid:[
                    dict(request_row_join=True,logits_sha256='a'*64)]})) for r in (2,5)])
            driver.post=post;driver.control_call=control
            rows=driver.stage(driver.output,'baseline',dict(name='b3.row17.visual_output_gain'))
            self.assertEqual([r['max_tokens'] for r in requests],[4,8])
            self.assertTrue(all(r['choices'][0]['text']=='red' for r in rows))
            self.assertTrue((driver.output/'baseline/0-4.request.json').is_file())

    def test_fixture_and_actual_image_request_are_bound_to_sha(self):
        raw=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=')
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'image.png';path.write_bytes(raw);sha=hashlib.sha256(raw).hexdigest()
            image=fixture(path,sha);request=body(image,'Describe this image.',4,'one')
            self.assertEqual(image['width'],1);self.assertEqual(image['height'],1)
            self.assertEqual(base64.b64decode(request['messages'][0]['content'][0]['image_url']['url'].split(',')[1]),raw)
            self.assertEqual(request['seed'],42);self.assertNotIn('prompt',request)
            with self.assertRaisesRegex(ValueError,'FIXTURE_SHA'):fixture(path,'0'*64)
            with self.assertRaisesRegex(ValueError,'REQUEST_CONTRACT'):body(image,'q',32,'one')

    def evidence(self):
        return dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(requests={'chatcmpl-one-0':[
            dict(request_row_join=True,logits_sha256='a'*64)]})) for r in (2,5)])

    def response(self,text):return dict(choices=[dict(index=0,message=dict(content=text),finish_reason='length')],usage=dict(completion_tokens=4))

    def test_real_chat_text_changes_and_exact_restoration_remain_visible(self):
        a=result(self.response('red'),self.evidence(),[2,5],'one',2,'b'*64)
        f=result(self.response('blue'),self.evidence(),[2,5],'one',2,'b'*64)
        r=result(self.response('red'),self.evidence(),[2,5],'one',2,'b'*64)
        self.assertNotEqual(a['choices'],f['choices']);self.assertEqual(a['choices'],r['choices'])
        self.assertEqual(a['hashes'],r['hashes']);self.assertEqual(a['tokens_per_second'],2)

    def test_missing_rank_wrong_request_and_missing_logits_refuse(self):
        for change,code in ((lambda e:e['ranks'].pop(),'RANK_SET'),
            (lambda e:e['ranks'][0]['value'].update(requests={'chatcmpl-other':[]}),'REQUEST_ID_MISMATCH'),
            (lambda e:e['ranks'][0]['value']['requests']['chatcmpl-one-0'][0].pop('logits_sha256'),'FULL_LOGITS')):
            e=self.evidence();change(e)
            with self.assertRaisesRegex(ValueError,code):result(self.response('red'),e,[2,5],'one',2,'b'*64)

    def test_nonfinite_does_not_fabricate_text(self):
        value=result(dict(status='NONFINITE_RESULT',choices=[]),self.evidence(),[2,5],'one',2,'b'*64)
        self.assertTrue(value['nonfinite']);self.assertEqual(value['choices'],[])
        with self.assertRaisesRegex(ValueError,'TEXT_CHOICE'):
            result(dict(choices=[]),self.evidence(),[2,5],'one',2,'b'*64)


if __name__=='__main__':unittest.main()
