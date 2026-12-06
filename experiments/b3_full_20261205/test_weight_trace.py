import unittest
from unittest import mock
import torch
from test_weights import module,runtime
from fault_injection.b3 import weights,weight_trace
from fault_injection.b3.runtime import Consumption
from fault_injection.b3.acceptance_trace import AcceptanceTrace


def prepare(head,handler='vocabulary_zero',**options):
    options={'token_ids':[10,11,12],**options} if handler=='vocabulary_zero' else options
    r=runtime(handler,[('lm_head',head)],**options)
    r.targets=['lm_head'];r.pending={};r.kv_pointers={};r.kv_ledger=None
    r.request_ids=['request-b','request-a'];r.sequence=1;r.failure=None
    r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='test',generation=1,recipe_sha256='a'*64)
    return r


class WeightTraceTests(unittest.TestCase):
    def test_precision_reference_keeps_semantics_and_parameter_bytes(self):
        head=module();head.weight=torch.nn.Parameter(torch.arange(-128,128,dtype=torch.int16).to(torch.int8).reshape(16,16),requires_grad=False)
        before=head.weight.clone();r=prepare(head,'generic',name='generic.weight.precision')
        oracle=weight_trace.reference(r,'lm_head',head.weight)
        self.assertTrue(torch.equal(before,head.weight))
        self.assertEqual(oracle.semantics['normalized_ulp_limit'],4)
        self.assertFalse(oracle.semantics['byte_gate_satisfied'])
        weights.activate(r,[('lm_head',head)])
        with Consumption(r):torch.mm(torch.ones((2,16),dtype=torch.int8),head.weight)
        for snapshot in r.snapshots:snapshot.restore()
        weight_trace.restored(r)
        self.assertTrue(r.acceptance_trace.summary()['complete'])
        self.assertTrue(torch.equal(before,head.weight))

    def test_precision_reference_does_not_accept_a_changed_replacement(self):
        head=module();head.weight=torch.nn.Parameter(torch.arange(64,dtype=torch.int8).reshape(16,4),requires_grad=False)
        before=head.weight.clone();r=prepare(head,'generic',name='generic.weight.precision')
        original=weight_trace.reference
        def wrong(*args):
            value=original(*args);value.value=value.value.clone();value.value[0,0]+=1;return value
        with mock.patch.object(weight_trace,'reference',side_effect=wrong):
            with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):weights.activate(r,[('lm_head',head)])
        self.assertTrue(torch.equal(before,head.weight))
        self.assertEqual(r.acceptance_trace.summary()['counts']['applied'],0)

    def test_real_matrix_reader_restore_and_actual_frame_ids(self):
        head=module();before=head.weight.clone();r=prepare(head)
        weights.activate(r,[('lm_head',head)])
        self.assertFalse(r.acceptance_trace.summary()['complete'])
        with Consumption(r):torch.mm(torch.ones((2,16),dtype=head.weight.dtype),head.weight)
        row=r.acceptance_trace.events[0]
        self.assertEqual(row['counts']['consumed'],1)
        self.assertEqual(row['request_reads'][0]['request_ids'],['request-b','request-a'])
        self.assertEqual(row['readers'],['aten::mm'])
        for snapshot in r.snapshots:snapshot.restore()
        weight_trace.restored(r)
        self.assertTrue(r.acceptance_trace.summary()['complete'])
        self.assertTrue(torch.equal(before,head.weight))
        self.assertEqual(r.acceptance_trace.summary()['count_basis'],'owned_parameter_region')

    def test_nonowner_zero_write_guard_and_missing_reader_does_not_fake_pass(self):
        head=module(16,32);r=prepare(head);weights.activate(r,[('lm_head',head)])
        self.assertEqual(r.acceptance_trace.summary()['counts']['eligible'],0)
        self.assertEqual(r.acceptance_trace.events[0]['reason'],'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK')
        self.assertFalse(r.acceptance_trace.summary()['qualification_granted'])
        head=module();before=head.weight.clone();r=prepare(head);weights.activate(r,[('lm_head',head)])
        for snapshot in r.snapshots:snapshot.restore()
        weight_trace.restored(r)
        self.assertTrue(torch.equal(before,head.weight))
        self.assertFalse(r.acceptance_trace.summary()['complete'])
        self.assertEqual(r.acceptance_trace.events[0]['first_failure'],'REAL_PARAMETER_CONSUMER_NOT_OBSERVED')

    def test_reference_mismatch_is_before_any_parameter_write(self):
        head=module();before=head.weight.clone();r=prepare(head)
        with mock.patch.object(weight_trace,'reference',return_value=torch.ones((3,4),dtype=head.weight.dtype)):
            with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):weights.activate(r,[('lm_head',head)])
        self.assertTrue(torch.equal(before,head.weight))
        self.assertEqual(r.acceptance_trace.summary()['counts']['applied'],0)

    def test_integer_parameter_generic_math_and_restore(self):
        head=module();head.weight=torch.nn.Parameter(torch.arange(64,dtype=torch.int8).reshape(16,4),requires_grad=False)
        before=head.weight.clone();r=prepare(head,'generic',name='generic.weight.bitflip_sign')
        weights.activate(r,[('lm_head',head)])
        with Consumption(r):torch.mm(torch.ones((2,16),dtype=torch.int8),head.weight)
        for snapshot in r.snapshots:snapshot.restore()
        weight_trace.restored(r)
        self.assertTrue(r.acceptance_trace.summary()['complete'])
        self.assertTrue(torch.equal(before,head.weight))
