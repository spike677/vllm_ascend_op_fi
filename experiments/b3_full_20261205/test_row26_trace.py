import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.row26 import ResidualMode
from fault_injection.b3.row26_trace import prepare
from fault_injection.b3.acceptance_trace import AcceptanceTrace,supported
from test_row26 import context,proof
from test_native import add_norm
from trace_review import review_pages


def acceptance():
    r=context();r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='owner',generation=1,recipe_sha256='a'*64)
    return r


class Row26TraceTests(unittest.TestCase):
    def test_real_write_consumer_and_restore_with_unchanged_tail(self):
        r=acceptance();source=torch.full((129,3072),3,dtype=torch.bfloat16)
        residual=torch.full((129,5120),9,dtype=torch.bfloat16);before=residual.clone()
        with ResidualMode(r,'s',proof(r,source),residual):result,_=add_norm(torch.zeros_like(residual),residual)
        self.assertTrue(torch.equal(result[:,:3072],source));self.assertTrue(torch.equal(result[:,3072:],before[:,3072:]))
        self.assertTrue(torch.equal(residual,before));self.assertEqual(r.native.count(),0)
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        trace=r.acceptance_trace;self.assertTrue(trace.summary()['complete'])
        event=trace.events[0];self.assertEqual(event['physical_rows'],129)
        self.assertEqual(event['reader_calls'],1);self.assertEqual(event['counts']['applied'],1)
        self.assertEqual(event['producer']['request_ids'],['request-a'])
        self.assertEqual(review_pages([trace.page()],expected_identity=trace.identity)['status'],'TRACE_VERIFIED')

    def test_bad_reference_refuses_before_native_write(self):
        r=acceptance();source=torch.ones((2,3072),dtype=torch.bfloat16);residual=torch.full((2,5120),9,dtype=torch.bfloat16)
        import fault_injection.b3.row26 as module
        original=module.prepare
        def wrong(*args):
            target,replacement=original(*args);replacement[0,-1]+=1;return target,replacement
        with patch.object(module,'prepare',side_effect=wrong):
            with ResidualMode(r,'s',proof(r,source),residual):result,_=add_norm(torch.zeros_like(residual),residual)
        self.assertTrue(torch.equal(result,residual));self.assertEqual(r.native.copy_count,0)
        self.assertIn('REFERENCE_MISMATCH',r.failure);self.assertEqual(r.counts.tolist(),[[0,0,1]])

    def test_consumed_and_restored_are_not_invented_on_consumer_exception(self):
        r=acceptance();source=torch.ones((2,3072),dtype=torch.bfloat16);residual=torch.full((2,5120),9,dtype=torch.bfloat16)
        # Direct transition test: preparing and writing cannot complete the record.
        replacement=residual.clone();replacement[:,:3072]=source
        event,allowed=prepare(r,'s',proof(r,source),residual,replacement);self.assertTrue(allowed)
        r.acceptance_trace.applied(event)
        self.assertFalse(r.acceptance_trace.summary()['complete'])
        self.assertEqual(r.acceptance_trace.events[event]['counts']['consumed'],0)
        self.assertTrue(supported(dict(kind='native_attention',handler='attention_destination')))
        self.assertFalse(supported(dict(kind='native_attention',handler='unknown')))
