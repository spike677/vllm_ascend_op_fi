import unittest
import torch
from fault_injection.engines.collective_quant_error import quantize_dequantize,paired_output_error,compare_logprob_positions

class Row38Math(unittest.TestCase):
 def test_exact_reference_and_input_unchanged(self):
  x=torch.tensor([[0.1,-0.3,1.0],[2.5,-4.0,0.0]])
  old=x.clone();out,meta=quantize_dequantize(x)
  step=4/127
  ref=torch.tensor([[max(-128,min(127,round(float(v)/step)))*step for v in row] for row in x])
  torch.testing.assert_close(out,ref,rtol=0,atol=3e-7)
  self.assertTrue(torch.equal(x,old));self.assertEqual(meta['granularity'],'per_tensor');self.assertGreater(meta['changed_elements'],0)
 def test_zero_and_bf16_layout(self):
  x=torch.zeros((3,5),dtype=torch.bfloat16);out,m=quantize_dequantize(x)
  self.assertEqual(out.dtype,x.dtype);self.assertEqual(out.shape,x.shape);self.assertTrue(torch.equal(x,out));self.assertEqual(m['step'],0)
 def test_refuse_bad_input_and_mode(self):
  for x in [torch.tensor([float('nan')]),torch.tensor([float('inf')]),torch.tensor([],dtype=torch.float32),torch.ones(3,dtype=torch.int8)]:
   with self.assertRaises(ValueError):quantize_dequantize(x)
  with self.assertRaises(ValueError):quantize_dequantize(torch.ones(2),quant_bits=4)
 def test_same_tokens_different_probabilities(self):
  r=compare_logprob_positions([{'1':-.1,'2':-2}],[{'1':-.2,'2':-1.9}])
  self.assertTrue(r[0]['probability_values_changed']);self.assertEqual(r[0]['only_normal'],[])
  self.assertAlmostEqual(r[0]['logprob_deltas']['1'],-.1)
 def test_missing_candidates_not_imputed(self):
  r=compare_logprob_positions([{'1':-.1,'2':-2}],[{'1':-.1,'3':-2}])[0]
  self.assertFalse(r['probability_values_changed']);self.assertEqual(r['only_normal'],['2']);self.assertEqual(r['only_fault'],['3'])
 def test_paired_outputs_and_shape_guard(self):
  r=paired_output_error(torch.tensor([1.,2.]),torch.tensor([1.1,2.]))
  self.assertEqual(r['changed_elements'],1);self.assertAlmostEqual(r['relative_max_error'],.05,places=6)
  with self.assertRaises(ValueError):paired_output_error(torch.ones(2),torch.ones(3))
if __name__=='__main__':unittest.main()
