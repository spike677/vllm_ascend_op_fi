import copy
import types
import unittest
from unittest import mock
import torch
from test_weights import module,AscendW8A8DynamicLinearMethod
from test_weight_trace import prepare
from fault_injection.b3 import weights,weight_trace
from trace_review import review_pages,digest


def setup():
    head=module()
    head.quant_method=types.SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod())
    head.weight_scale=torch.tensor([1,2,3],dtype=torch.bfloat16)
    head.weight_scale_fp32=head.weight_scale.float()
    r=prepare(head,'weight_scale')
    r.weight_metadata=weights.prepare_metadata(r,[('lm_head',head)])
    return head,r


def finish(head,r,*,read=True):
    if read:weight_trace.consumed(r,head.weight_scale.untyped_storage().data_ptr(),'npu_quant_matmul')
    for snapshot in r.snapshots:snapshot.restore()
    weight_trace.restored(r)


class ScaleTraceTests(unittest.TestCase):
    def test_primary_consumption_and_both_physical_regions_proven(self):
        head,r=setup();before=head.weight_scale.clone()
        weights.activate(r,[('lm_head',head)])
        self.assertEqual(len(r.acceptance_trace.events),1)
        self.assertNotIn(head.weight_scale_fp32.untyped_storage().data_ptr(),r.weight_trace_readers)
        finish(head,r)
        page=r.acceptance_trace.page()
        self.assertEqual(review_pages([page],expected_identity=page['identity'])['status'],'TRACE_VERIFIED')
        aux=page['events'][0]['auxiliary_regions'][0]
        self.assertFalse(aux['consumed']);self.assertTrue(aux['restored'])
        self.assertTrue(torch.equal(head.weight_scale,before))
        self.assertTrue(torch.equal(head.weight_scale_fp32,before.float()))

    def test_mirror_without_primary_reader_is_not_complete(self):
        head,r=setup();weights.activate(r,[('lm_head',head)])
        weight_trace.consumed(r,head.weight_scale_fp32.untyped_storage().data_ptr(),'fake_reader')
        finish(head,r,read=False)
        self.assertFalse(r.acceptance_trace.summary()['complete'])
        self.assertEqual(r.acceptance_trace.events[0]['first_failure'],'REAL_PARAMETER_CONSUMER_NOT_OBSERVED')

    def test_bad_auxiliary_reference_rejects_before_either_write(self):
        head,r=setup();before=head.weight_scale.clone();original=weight_trace.reference
        def reference(runtime,site,target):
            value=original(runtime,site,target)
            return value+1 if target.dtype==torch.float32 else value
        with mock.patch.object(weight_trace,'reference',side_effect=reference):
            with self.assertRaisesRegex(ValueError,'MIRROR_REFERENCE_MISMATCH'):
                weights.activate(r,[('lm_head',head)])
        self.assertTrue(torch.equal(head.weight_scale,before))
        self.assertTrue(torch.equal(head.weight_scale_fp32,before.float()))
        self.assertEqual(len(r.snapshots),0)

    def test_failed_auxiliary_restore_invalidates_whole_logical_operation(self):
        head,r=setup();weights.activate(r,[('lm_head',head)])
        weight_trace.consumed(r,head.weight_scale.untyped_storage().data_ptr(),'npu_quant_matmul')
        r.snapshots[0].restore()
        weight_trace.restored(r)
        self.assertFalse(r.acceptance_trace.summary()['complete'])
        self.assertEqual(r.failure,'B3_SCALE_MIRROR_RESTORE_MISMATCH')
        r.snapshots[1].restore()

    def test_reviewer_requires_auxiliary_not_only_document_complete_flag(self):
        head,r=setup();weights.activate(r,[('lm_head',head)]);finish(head,r)
        for change in ('missing','wrong_write','fake_read','no_restore','wrong_layout'):
            doc=copy.deepcopy(r.acceptance_trace.document());row=doc['events'][0]
            if change=='missing':row.pop('auxiliary_regions')
            else:
                aux=row['auxiliary_regions'][0]
                if change=='wrong_write':aux['actual_write']['logical_sha256']='0'*64
                if change=='fake_read':aux['consumed']=True
                if change=='no_restore':aux['restored']=False
                if change=='wrong_layout':aux['original']['shape']=[1,3]
            doc.pop('sha256');doc['sha256']=digest(doc)
            events=doc.pop('events');doc['event_count']=len(events)
            page=dict(identity=doc['identity'],cursor=0,next_cursor=None,events=events,summary=doc)
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,'SCALE_MIRROR'):
                review_pages([page],expected_identity=doc['identity'])
