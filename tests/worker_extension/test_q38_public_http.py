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


if __name__=='__main__':unittest.main()
