import base64,types,unittest
import torch
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from fault_injection.b3 import acceptance_diagnostic as diagnostic


class DiagnosticTests(unittest.TestCase):
    def runtime(self):
        return types.SimpleNamespace(acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64),sequence=2,request_ids=['r'])

    def test_nan_payload_differences_and_raw_roundtrip(self):
        a=torch.tensor([32705,-63,0],dtype=torch.int16).view(torch.bfloat16)
        b=torch.tensor([32767,-1,0],dtype=torch.int16).view(torch.bfloat16)
        ids,n=diagnostic.differences(a,b)
        self.assertEqual(ids,[0,1]);self.assertEqual(n,2)
        encoded=diagnostic.raw(a)
        self.assertEqual(base64.b64decode(encoded['raw_base64']),a.view(torch.uint8).numpy().tobytes())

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
