"""Run the real isolated service request builder with synthetic trial files."""
import importlib.util
import io
from tempfile import TemporaryDirectory
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

FILE = Path(__file__).resolve().parents[2] / 'tools/service_validation/measure_request.py'


def driver(operation, digest='finite'):
    data = {'profile.json': dict(operation=operation), 'prompts.json': {},
            'build.json': dict(sha256=digest)}
    spec = importlib.util.spec_from_file_location('isolated_probe', FILE)
    m = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, DCAT_TEST_URL='http://127.0.0.1:19731',
                    DCAT_SERVICE_PROFILE='v41-tp2-ep2'), \
            patch.object(Path, 'read_bytes', lambda p: json.dumps(data[p.name]).encode()), \
            patch.object(Path, 'is_file', return_value=False), \
            patch.dict(sys.modules, service_trial21=SimpleNamespace(
                OUTPUT_BUILDS=('inf',), OUTPUT_NAME='nonfinite', SAMPLING_WHEEL='random',
                RANGE_BUILDS=('cancel','row_parallel'), RANGE_NAME='range')):
        spec.loader.exec_module(m)
    return m


class ScoreInputs(unittest.TestCase):
    def test_all_measurements(self):
        for op, size in [('multi-measure', 8), ('roles-measure', 3), ('roles-long-measure', 1)]:
            with self.subTest(op=op):
                m = driver(op)
                prompts = [[i]*4098 if size==1 else [i,2] for i in range(size)]
                req = m.trial_request(prompts,4,False)
                self.assertEqual(req['prompt'], prompts[0] if size == 1 else prompts)
                self.assertEqual(req['logprobs'],1)
                self.assertTrue(req['return_tokens_as_token_ids'] and req['return_token_ids'])

    def test_sent_request_and_unmodified_response(self):
        raw = json.dumps(dict(usage={},choices=[
            dict(index=1,text='',token_ids=[3],logprobs=None),
            dict(index=0,text='',token_ids=[2],logprobs=dict(token_logprobs=[-0.5]))])).encode()
        for op in ('multi-measure','roles-measure','roles-long-measure'):
            m = driver(op)
            with TemporaryDirectory() as tmp, patch.object(m.urllib.request,'urlopen',
                                                             return_value=io.BytesIO(raw)) as api:
                m.OUT = Path(tmp)
                result = m.infer('work',[[1],[2]],1)
                sent = json.loads(api.call_args.args[0].data)
                self.assertEqual(sent['logprobs'],1)
                self.assertTrue(sent['return_tokens_as_token_ids'])
                self.assertEqual(result['tokens'],[[2],[3]])
                self.assertEqual(result['score_request']['returned'],[1,0])
                self.assertEqual((m.OUT/'work.raw').read_bytes(),raw)

    def test_no_score_leakage(self):
        for op in ('multi','roles','roles-long','multi-load','roles-load','roles-long-load'):
            self.assertNotIn('logprobs',driver(op).completion([[1]],4))
        self.assertNotIn('logprobs',driver('roles-measure','cancel').trial_request([[1]],4,False))
        v = driver('roles-measure','row_parallel')
        self.assertEqual(v.TOKEN_ONLY_NAME,'range')
        self.assertNotIn('logprobs',v.trial_request([[1]],4,False))
        self.assertEqual(v.completion([[1]],4,off_scores=True)['logprobs'],1)
        m = driver('roles-measure','inf')
        self.assertNotIn('logprobs',m.trial_request([[1]],4,False))
        self.assertEqual(m.completion([[1]],4,off_scores=True)['logprobs'],1)
        self.assertEqual(driver('roles-measure','random').trial_request([[1]],4,True)['temperature'],0.8)
