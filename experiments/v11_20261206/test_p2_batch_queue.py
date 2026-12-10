import importlib.util
from pathlib import Path
import tempfile,threading,unittest
from unittest.mock import patch

path=Path(__file__).resolve().parents[2]/'tools/p2_measurement/b3_effect.py'
spec=importlib.util.spec_from_file_location('dcatpfi_tools.p2_batch_test',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class QueueTests(unittest.TestCase):
    def exercise(self,error=None):
        with tempfile.TemporaryDirectory() as tmp:
            m=module.Measure('http://127.0.0.1:19596',tmp,'quant.batch_scale_crowding')
            paused=[False];queued=threading.Event();resume=threading.Event();calls=[]
            m.paused=lambda:paused[0]
            def post(path,body,label):
                calls.append((path,body.copy()))
                if path.startswith('/pause'):
                    paused[0]=True;return {'status':'paused'}
                if path=='/resume':
                    self.assertTrue(queued.is_set());paused[0]=False;resume.set();return {'status':'resumed'}
                self.assertTrue(paused[0]);queued.set()
                if error:raise error
                self.assertTrue(resume.wait(2));return {'choices':[{'index':i} for i in range(8)]}
            m.post=post
            def delay(seconds):self.assertTrue(queued.wait(2))
            body=dict(prompt=[[i] for i in range(8)],max_tokens=1)
            with patch.object(module.time,'sleep',delay):
                if error:
                    with self.assertRaises(RuntimeError) as caught:m.queued_batch(body,'fault')
                    self.assertIs(caught.exception,error)
                else:self.assertEqual(len(m.queued_batch(body,'fault')['choices']),8)
            self.assertFalse(paused[0]);self.assertEqual(calls[1][1],body)
            self.assertEqual([c[0] for c in calls],['/pause?mode=wait&clear_cache=false','/v1/completions','/resume'])
    def test_same_single_token_payload_enqueued_while_paused(self):self.exercise()
    def test_request_failure_resumes_only_owned_pause_and_preserves_first(self):self.exercise(RuntimeError('FIRST'))
    def test_foreign_pause_never_resumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            m=module.Measure('http://127.0.0.1:19596',tmp,'quant.batch_scale_crowding');m.paused=lambda:True
            m.post=lambda *a:(_ for _ in ()).throw(AssertionError('must not call'))
            with self.assertRaisesRegex(ValueError,'OTHER_CONTROLLER'):m.queued_batch({},'fault')

if __name__=='__main__':unittest.main()
