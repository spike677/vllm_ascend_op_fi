import types
import unittest
from unittest.mock import patch
import n1_determinism as d


class DeterminismObserverTests(unittest.TestCase):
    def setUp(self):d.CALLS.clear();d.ERRORS.clear()

    def test_calls_once_preserves_return_and_arguments(self):
        calls=[];receipt=[];sentinel=object()
        def setter(*a,**k):calls.append((a,k));return sentinel
        npu=types.SimpleNamespace(set_deterministic_level=setter)
        d.observe_setter(npu,receipt.append)
        self.assertIs(npu.set_deterministic_level(3),sentinel)
        self.assertEqual(calls,[((3,),{})]);self.assertEqual(receipt[0]['level'],3)
        self.assertTrue(receipt[0]['returned'])

    def test_original_error_is_retained_without_retry(self):
        error=RuntimeError('first');calls=[];receipt=[]
        def setter(level):calls.append(level);raise error
        npu=types.SimpleNamespace(set_deterministic_level=setter)
        d.observe_setter(npu,receipt.append)
        with self.assertRaises(RuntimeError) as raised:npu.set_deterministic_level(3)
        self.assertIs(raised.exception,error);self.assertEqual(calls,[3]);self.assertFalse(receipt[0]['returned'])

    def test_no_authority_refuses_install_and_does_not_call_setter(self):
        with patch.dict('os.environ',{'DCAT_N1_DETERMINISM_TRACE':'1','DCAT_V2_READONLY_AUTHORITY':''}):
            with self.assertRaisesRegex(ValueError,'AUTHORITY'):d.install()

    def test_duplicate_instrumentation_refused(self):
        npu=types.SimpleNamespace(set_deterministic_level=lambda x:None)
        d.observe_setter(npu,lambda x:None)
        with self.assertRaisesRegex(ValueError,'ALREADY_INSTALLED'):d.observe_setter(npu,lambda x:None)

    def test_capture_failure_does_not_replace_first_upstream_error(self):
        error=RuntimeError('upstream first')
        def setter(level):raise error
        def emit(record):raise OSError('evidence disk')
        npu=types.SimpleNamespace(set_deterministic_level=setter)
        d.observe_setter(npu,emit)
        with self.assertRaises(RuntimeError) as raised:npu.set_deterministic_level(3)
        self.assertIs(raised.exception,error);self.assertEqual(d.ERRORS,['OSError'])


if __name__=='__main__':unittest.main()
