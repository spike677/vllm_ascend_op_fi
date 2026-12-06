import base64,types,unittest
import torch
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from fault_injection.b3 import acceptance_diagnostic as diagnostic


class DiagnosticTests(unittest.TestCase):
    def test_failed_reference_preserves_producer_words_and_failure_verdict(self):
        r=self.runtime();trace=r.acceptance_trace
        i=trace.begin(site='comm',frame=2,request_ids=['r'],eligible=True)
        original=torch.tensor([32705],dtype=torch.int16).view(torch.bfloat16)
        other=torch.tensor([32767],dtype=torch.int16).view(torch.bfloat16)
        with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):trace.prepare(i,original,other,original)
        event=trace.events[i];proof=event['reference_input_diagnostic']
        self.assertEqual(base64.b64decode(proof['original_region']['raw_base64']),original.view(torch.uint8).numpy().tobytes())
        self.assertEqual(proof['original_role'],'PRE_MUTATION_REGION_NOT_GENERAL_TRANSFORM_INPUT')
        self.assertEqual(event['first_failure'],'REFERENCE_MISMATCH');self.assertEqual(event['counts']['applied'],0)

    def runtime(self):
        return types.SimpleNamespace(acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64),sequence=2,request_ids=['r'])

    def test_nan_payload_differences_and_raw_roundtrip(self):
        a=torch.tensor([32705,-63,0],dtype=torch.int16).view(torch.bfloat16)
        b=torch.tensor([32767,-1,0],dtype=torch.int16).view(torch.bfloat16)
        ids,n=diagnostic.differences(a,b)
        self.assertEqual(ids,[0,1]);self.assertEqual(n,2)
        encoded=diagnostic.raw(a)
        self.assertEqual(base64.b64decode(encoded['raw_base64']),a.view(torch.uint8).numpy().tobytes())
        self.assertEqual(diagnostic.selected_words(a,[1,0]).view(torch.int16).tolist(),[-63,32705])

    def test_slot_capture_once_does_not_change_counts_or_tensors(self):
        r=self.runtime();event=r.acceptance_trace.begin(site='s',frame=2,request_ids=['r'],eligible=True)
        a=torch.zeros(2);b=torch.ones(2);before=dict(r.acceptance_trace.events[event]['counts'])
        diagnostic.slot(r,event,a,b);saved=r.acceptance_trace.events[event]['failure_input_diagnostic']
        diagnostic.slot(r,event,a,b*2)
        self.assertIs(r.acceptance_trace.events[event]['failure_input_diagnostic'],saved)
        self.assertEqual(r.acceptance_trace.events[event]['counts'],before)
        self.assertTrue(torch.equal(a,torch.zeros(2)))

    def test_head_captures_only_failed_rows_and_immutable_weight_source(self):
        r=self.runtime();x=torch.ones((2,64),dtype=torch.bfloat16);w=torch.ones((20,64),dtype=torch.bfloat16)
        actual=torch.ones((2,20),dtype=torch.bfloat16);ref=actual.clone();ref[-1,3]=2
        diagnostic.head(r,'head',x,w,None,actual,ref,'aten::mm')
        row=r._acceptance_head_diagnostic
        self.assertEqual(row['difference_columns'],[3]);self.assertEqual(row['input_last_row']['shape'],[1,64])
        self.assertEqual(row['weight_rows']['shape'],[1,64]);self.assertEqual(row['root_cause'],'UNCLASSIFIED')
        self.assertEqual(r.acceptance_trace.events,[])

    def test_budget_and_layout_refuse_without_truncating_claim(self):
        with self.assertRaisesRegex(ValueError,'BUDGET'):diagnostic.raw(torch.zeros(512*1024+1,dtype=torch.uint8))
        with self.assertRaisesRegex(ValueError,'LAYOUT'):diagnostic.differences(torch.zeros(2),torch.zeros(3))

    def test_large_slots_keep_full_hash_and_independent_failure_stages(self):
        r=self.runtime();a=torch.zeros(300000);b=a.clone();b[200000]=1
        for stage in ('REFERENCE','ACTUAL_WRITE'):
            event=r.acceptance_trace.begin(site='s',frame=2,request_ids=['r'],eligible=True)
            diagnostic.slot(r,event,a,b,stage=stage)
            row=r.acceptance_trace.events[event]['failure_input_diagnostic']
            self.assertEqual(row['stage'],stage)
            self.assertEqual(row['actual_write']['capture_scope'],'DIFFERENCE_ELEMENTS')
            self.assertEqual(row['actual_write']['shape'],[300000])
            self.assertEqual(row['actual_write']['positions'],[200000])
            self.assertEqual(row['actual_write']['selected']['shape'],[1])
