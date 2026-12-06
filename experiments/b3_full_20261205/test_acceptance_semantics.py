import unittest
import torch
from fault_injection.b3 import acceptance_reference as ref
from fault_injection.b3.acceptance_semantics import uniform,fp8,ReferenceValue
from fault_injection.b3.acceptance_trace import AcceptanceTrace


class SemanticEvidenceTests(unittest.TestCase):
    def test_semantic_success_never_relaxes_byte_write_gate(self):
        x=torch.tensor([[.25,-.25,10.,-10.]],dtype=torch.bfloat16)
        expected,_=ref.activation_reference(x,torch.ones(1),'saturation',evidence=True)
        self.assertIsInstance(expected,ReferenceValue)
        self.assertFalse(expected.semantics['byte_gate_satisfied'])
        bad=expected.value.clone();bad[0,0]+=1
        trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
        event=trace.begin(site='q',frame=1,request_ids=['r'],eligible=True)
        with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):trace.prepare(event,bad,bad,expected)
        self.assertEqual(trace.events[event]['counts']['applied'],0)

    def test_fp8_stages_and_pre_scale_cover_actual_domain(self):
        x=torch.linspace(-448,448,4097).reshape(1,1,-1)
        for granularity in ('token','head'):
            for form in ('integer','floating'):
                for source in (None,x*.37):
                    report=ref.key_reference(x,granularity=granularity,format=form,pre_rope=source,evidence=True)
                    self.assertEqual(report.semantics['status'],'SEMANTIC_SCOPE_PASSED')
        x=torch.tensor([.7,1.5,7.,-7.])
        with self.assertRaisesRegex(ValueError,'FP8_STAGES_REQUIRED'):
            fp8(x,torch.tensor(1.),torch.tensor(1.),x,torch.zeros_like(x),torch.zeros_like(x),stages={})
        stages={k:torch.tensor([v]) for k,v in dict(log=0.,exponent=0.,quantum=.125,ratio=8.,nearest_code=8.,coarse_log=0.,coarse_exponent=0.,coarse_quantum=.5,coarse_ratio=2.,coarse_code=2.).items()}
        with self.assertRaisesRegex(ValueError,'FP8_COARSE_MUL_ULP'):
            fp8(torch.tensor([1.]),torch.tensor(1.),torch.tensor(1.),torch.tensor([1.]),torch.tensor([1.]),torch.tensor([1.25]),stages=stages)

    def test_uniform_bounds_are_specific_and_reject_wrong_scale(self):
        args=(torch.tensor([-63.5],dtype=torch.float64),torch.tensor(1.),torch.tensor(1.),torch.tensor([-63.499996]),torch.tensor([-63]))
        self.assertEqual(uniform(*args,lo=-128,hi=127)['boundary_differences'],1)
        with self.assertRaisesRegex(ValueError,'SCALE_2_ULP'):
            uniform(args[0],args[1],torch.tensor(1.01),args[3],args[4],lo=-128,hi=127)
        with self.assertRaisesRegex(ValueError,'DEVICE_CODE'):
            uniform(*args[:-1],torch.tensor([-62]),lo=-128,hi=127)

    def test_precision_and_zero_scale_have_semantics(self):
        for x in (torch.tensor([-128,-64,0,64,127],dtype=torch.int8),torch.zeros(8),torch.linspace(-5,5,129).bfloat16()):
            record=ref.precision_reference(x,evidence=True)
            self.assertEqual(record.semantics['scope'],'generic_precision')
            self.assertEqual(record.semantics['elements'],x.numel())
        x=torch.zeros((2,3),dtype=torch.bfloat16)
        for mode in ('saturation','requant','floor','batch'):
            q,s=ref.activation_reference(x,torch.zeros(2),mode,evidence=True)
            self.assertEqual(q.semantics,s.semantics)
