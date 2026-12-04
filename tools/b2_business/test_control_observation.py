"""Control monitoring must detect requests without modifying Worker hooks."""
import io
import unittest
from unittest.mock import patch
from tools.b2_business import control_observation as control


class ControlObservationTests(unittest.TestCase):
    def test_health_accepts_empty_200_not_json(self):
        response=io.BytesIO(b'');response.status=200
        with patch.object(control.urllib.request,'urlopen',return_value=response):
            self.assertEqual(control.health(),dict(status=200,body=''))
        response=io.BytesIO(b'not ready');response.status=503
        with patch.object(control.urllib.request,'urlopen',return_value=response), self.assertRaisesRegex(ValueError,'NOT_READY'):
            control.health()

    def snapshot(self, text):
        with patch.object(control.urllib.request, 'urlopen', return_value=io.BytesIO(text.encode())):
            return control.snapshot()

    def test_requires_all_counters(self):
        with self.assertRaisesRegex(ValueError, 'CONTROL_API_COUNTERS_REQUIRED'):
            self.snapshot('vllm:request_success_total 1\n')

    def test_rejects_invalid_or_duplicate_counter(self):
        for value in ('nan', '-1'):
            with self.assertRaisesRegex(ValueError, 'CONTROL_COUNTER_INVALID'):
                self.snapshot('vllm:request_success_total '+value+'\n')
        with self.assertRaisesRegex(ValueError, 'CONTROL_COUNTER_INVALID'):
            self.snapshot('vllm:request_success_total 1\nvllm:request_success_total 1\n')

    def test_never_erases_intermediate_change(self):
        before=self.snapshot('\n'.join(name+' 1' for name in control.NAMES))
        changed=dict(before,counters={key:2 for key in before['counters']})
        with patch.object(control,'snapshot',side_effect=[before,changed,before,before,before,before]), patch.object(control.time,'sleep'):
            result=control.unchanged(before)
        self.assertEqual(result['status'],'FAILED_AUTOMATIC_REQUEST_OBSERVED')
        self.assertEqual(len(result['after']),6)

    def test_unchanged_control(self):
        before=self.snapshot('\n'.join(name+' 1' for name in control.NAMES))
        with patch.object(control,'snapshot',return_value=before), patch.object(control.time,'sleep'):
            self.assertEqual(control.unchanged(before)['status'],'PASSED')


if __name__=='__main__':unittest.main()
