import copy
import inspect
import json
import math
import unittest

import torch

import primitives
from nonfinite_response_check import review


class PilotPrimitives(unittest.TestCase):
    def test_weight_full_int8_domain(self):
        x = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8)
        original = x.clone()
        want = torch.tensor([min(127, n + 96) for n in range(-128, 128)], dtype=torch.int8)
        got = primitives.weight_requant(x)
        self.assertTrue(torch.equal(got, want))
        self.assertTrue(torch.equal(x, original))
        self.assertNotEqual(got.data_ptr(), x.data_ptr())

    def test_fraction_full_bfloat16_domain(self):
        words = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        x = words.view(torch.bfloat16)
        want = []
        # Independent sign/exponent/fraction decomposition, not a repeat of
        # the vector mask implementation.
        for unsigned in range(65536):
            sign, magnitude = divmod(unsigned, 32768)
            exponent, fraction = divmod(magnitude, 128)
            if exponent != 255:
                fraction = 0
            result = sign * 32768 + exponent * 128 + fraction
            want.append(result if result < 32768 else result - 65536)
        got = primitives.activation_precision(x).view(torch.int16)
        self.assertTrue(torch.equal(got, torch.tensor(want, dtype=torch.int16)))
        self.assertTrue(torch.equal(x.view(torch.int16), words))

    def test_norm_gain_and_private_storage(self):
        x = torch.tensor([-2, -0.0, 0, 0.5, 2], dtype=torch.bfloat16)
        original = x.clone()
        y = primitives.norm_output(x)
        self.assertTrue(torch.equal(y, torch.tensor([-512,-0.0,0,128,512], dtype=x.dtype)))
        self.assertTrue(torch.equal(x.view(torch.int16), original.view(torch.int16)))
        self.assertNotEqual(x.data_ptr(), y.data_ptr())

    def test_norm_overflow_is_observable_not_clipped(self):
        x = torch.tensor([torch.finfo(torch.bfloat16).max], dtype=torch.bfloat16)
        self.assertTrue(torch.isposinf(primitives.norm_output(x)).all())

    def test_key_scalar_reference_saturation_zero_and_ties(self):
        # A maximum of 112 makes the declared INT4 scale exactly 1. The
        # half-integers exercise nearest-even on both signs; endpoints clip.
        values = [[[112, -112, 0.5, -0.5], [1.5,-1.5,2.5,-2.5]],
                  [[0,0,0,0],[0,0,0,0]]]
        x = torch.tensor(values, dtype=torch.bfloat16)
        original = x.clone()
        want=[]
        for token in values:
            maximum=max(abs(v) for head in token for v in head)
            step=maximum/7/16
            want.append([[0.0 if step==0 else max(-7,min(7,round(v/step)))*step
                          for v in head] for head in token])
        got, valid = primitives.key_integer_token_post(x)
        self.assertTrue(valid)
        self.assertTrue(torch.equal(got, torch.tensor(want,dtype=x.dtype)))
        self.assertTrue(torch.equal(x, original))
        self.assertGreater(float((got-x).abs().max()), 1)

    def test_key_invalid_is_not_partially_transformed(self):
        x = torch.tensor([[[1,2],[3,float('nan')]]], dtype=torch.bfloat16)
        got, valid = primitives.key_integer_token_post(x)
        self.assertFalse(valid)
        self.assertTrue(torch.equal(x.view(torch.int16), got.view(torch.int16)))

    def test_strided_input_preserves_shape_and_source(self):
        x=torch.arange(24,dtype=torch.float32).reshape(4,6).to(torch.bfloat16)[:,::2]
        saved=x.clone()
        for fn in (primitives.norm_output, primitives.activation_precision):
            y=fn(x)
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(torch.equal(x,saved))

    def test_layout_refusals(self):
        for fn in (primitives.norm_output,primitives.activation_precision,
                   primitives.weight_requant,primitives.key_integer_token_post):
            with self.subTest(fn=fn.__name__),self.assertRaises(ValueError):
                fn(torch.ones(2,dtype=torch.float32))
        with self.assertRaises(ValueError):
            primitives.key_integer_token_post(torch.ones(3,dtype=torch.bfloat16))

    def test_no_host_readback_in_candidate_kernels(self):
        source=inspect.getsource(primitives)
        for call in ('.cpu(','.item(','.tolist(','.numpy(','.synchronize('):
            self.assertNotIn(call,source)


class NonfiniteContract(unittest.TestCase):
    def setUp(self):
        self.data=dict(object='dcatpfi.fault_result',status='NONFINITE_RESULT',
            request_id='request-1',choices=[],fault=dict(
                code='INJECTED_NONFINITE_LOGITS',injection_attribution='PROVEN',
                recipe_sha256='a'*64,ranks=[dict(rank=r,request_id='request-1',
                    nan=1 if r==0 else 0,posinf=0,neginf=0,evidence_sha256='b'*64)
                    for r in (0,1)]))

    def run_review(self,data=None):
        return review(json.dumps(self.data if data is None else data),
                      request_id='request-1',expected_ranks=[0,1])

    def test_one_rank_nonfinite_is_group_result_not_api_proof(self):
        result=self.run_review()
        self.assertEqual(result['status'],'RESPONSE_SCHEMA_VALID')
        self.assertFalse(result['api_integration_proven'])
        self.assertFalse(result['recovery_proven'])

    def test_missing_or_duplicate_rank(self):
        for ranks in ([self.data['fault']['ranks'][0]],
                      [self.data['fault']['ranks'][0]]*2):
            with self.subTest(ranks=ranks),self.assertRaises(ValueError):
                value=copy.deepcopy(self.data);value['fault']['ranks']=ranks
                self.run_review(value)

    def test_request_mismatch(self):
        self.data['fault']['ranks'][1]['request_id']='previous-request'
        with self.assertRaises(ValueError):self.run_review()

    def test_proof_and_cause_required(self):
        for key,value in (('injection_attribution','UNKNOWN'),('recipe_sha256','')):
            with self.subTest(key=key),self.assertRaises(ValueError):
                data=copy.deepcopy(self.data);data['fault'][key]=value
                self.run_review(data)

    def test_no_fabricated_choice(self):
        self.data['choices']=[dict(text='safe replacement answer')]
        with self.assertRaises(ValueError):self.run_review()

    def test_json_numbers_must_be_finite(self):
        for number in (float('nan'),float('inf'),-float('inf')):
            with self.subTest(number=number),self.assertRaises(ValueError):
                self.data['extra']=number
                self.run_review()
        with self.assertRaises(ValueError):
            review(json.dumps(self.data).replace('-Infinity','1e999'),
                   request_id='request-1',expected_ranks=[0,1])

    def test_negative_or_boolean_count(self):
        for count in (-1,True):
            with self.subTest(count=count),self.assertRaises(ValueError):
                self.data['fault']['ranks'][0]['nan']=count
                self.run_review()

    def test_zero_observations(self):
        self.data['fault']['ranks'][0]['nan']=0
        with self.assertRaises(ValueError):self.run_review()


if __name__=='__main__':
    unittest.main()
