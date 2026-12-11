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

    def test_scale_companion_needs_restore_but_not_a_fabricated_qmm_read(self):
        from test_weights import AscendW8A8DynamicLinearMethod
        import types
        head=module();head.weight_scale=torch.tensor([1.,2.,3.,4.],dtype=torch.bfloat16);head.weight_scale_fp32=head.weight_scale.float()
        head.quant_method=types.SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod())
        r=prepare(head,'weight_scale');r.weight_metadata=weights.prepare_metadata(r,[('lm_head',head)])
        weights.activate(r,[('lm_head',head)])
        # Only the actual primary scale is an operand of the unchunked QMM.
        weight_trace.consumed(r,head.weight_scale.untyped_storage().data_ptr(),'npu::npu_quant_matmul')
        for snapshot in r.snapshots:snapshot.restore()
        weight_trace.restored(r)
        self.assertTrue(r.acceptance_trace.summary()['complete'])

    def test_scale_bundle_companion_and_primary_fail_independently(self):
        from test_weights import AscendW8A8DynamicLinearMethod
        import types
        for failure in (None,'missing_reader','derived_restore','primary_restore'):
            with self.subTest(failure=failure):
                head=module();head.weight_scale=torch.tensor([1.,2.,3.,4.],dtype=torch.bfloat16);head.weight_scale_fp32=head.weight_scale.float()
                head.quant_method=types.SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod())
                r=prepare(head,'weight_scale');r.weight_metadata=weights.prepare_metadata(r,[('lm_head',head)])
                weights.activate(r,[('lm_head',head)])
                if failure!='missing_reader':weight_trace.consumed(r,head.weight_scale.untyped_storage().data_ptr(),'npu::npu_quant_matmul')
                for snapshot in r.snapshots:snapshot.restore()
                if failure=='derived_restore':head.weight_scale_fp32.add_(1)
                if failure=='primary_restore':head.weight_scale.add_(1)
                weight_trace.restored(r)
                doc=r.acceptance_trace.document();self.assertEqual(doc['complete'],failure is None)
                self.assertEqual(doc['count_basis'],'owned_parameter_bundle');self.assertEqual(len(doc['events']),1)
                row=doc['events'][0];self.assertFalse(row['companion']['numeric_reader']);self.assertTrue(row['companion']['applied'])
                self.assertEqual(row['counts']['applied'],1);self.assertEqual(r.counts[0,0].item(),2)
                if failure is None:
                    self.assertEqual(row['readers'],['npu::npu_quant_matmul']);self.assertTrue(row['companion']['restored'])
                else:self.assertEqual(row['counts']['failed'],1)

    def test_scale_companion_reference_mismatch_is_before_either_write(self):
        from test_weights import AscendW8A8DynamicLinearMethod
        import types
        head=module();head.weight_scale=torch.tensor([1.,2.,3.,4.],dtype=torch.bfloat16);head.weight_scale_fp32=head.weight_scale.float()
        head.quant_method=types.SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod())
        r=prepare(head,'weight_scale');r.weight_metadata=weights.prepare_metadata(r,[('lm_head',head)])
        primary=head.weight_scale.clone();derived=head.weight_scale_fp32.clone();original=weight_trace.reference
        def reference(runtime,site,target):
            result=original(runtime,site,target)
            return result+1 if target is head.weight_scale_fp32 else result
        with mock.patch.object(weight_trace,'reference',side_effect=reference),self.assertRaisesRegex(ValueError,'COMPANION_REFERENCE'):
            weights.activate(r,[('lm_head',head)])
        self.assertTrue(torch.equal(primary,head.weight_scale));self.assertTrue(torch.equal(derived,head.weight_scale_fp32))
        self.assertEqual(r.acceptance_trace.summary()['counts']['applied'],0)
