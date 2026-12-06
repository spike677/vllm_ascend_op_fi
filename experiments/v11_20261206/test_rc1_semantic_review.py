import unittest
from rc1_semantic_review import check


class SemanticReviewTests(unittest.TestCase):
    def test_head_matmul_bounds_do_not_replace_byte_gate(self):
        r=dict(schema='dcat.b3.semantic.v1',status='SEMANTIC_SCOPE_PASSED',scope='head_reverse32',reference_dtype='CPU_float64',
            dot_accumulator_unit_roundoff=2.**-24,dot_gamma='k*u/(1-k*u)',dot_final_rounding='BF16_RNE_INTERVAL',dot_max_terms=160,dot_max_bound_ratio=.5,addition='EXACT_BF16_BITS',mantissa='EXACT_SIGN_EXPONENT_BITS',
            parts=32,order='reverse',elements=32,byte_gate_satisfied=False)
        e=dict(counts=dict(eligible=1),semantic_reference=r)
        self.assertEqual(check('lm_head.accumulation_precision',e,required=True),r)
        for changes in ({'dot_accumulator_unit_roundoff':2.**-23},{'dot_max_bound_ratio':2},{'dot_max_terms':320},{'parts':16},{'order':'forward'},{'byte_gate_satisfied':True}):
            with self.assertRaises(ValueError):check('lm_head.accumulation_precision',dict(e,semantic_reference=dict(r,**changes)),required=True)

    def test_visual_ternary_requires_three_levels_and_output_cast_proof(self):
        r=dict(self.record(),lo=-1,hi=1,output_scope='torch.bfloat16',output_ulp_limit=1)
        e=dict(counts=dict(eligible=1),semantic_reference=r)
        self.assertEqual(check('vision.operand_quant',e,required=True),r)
        for changes in ({'hi':127},{'output_ulp_limit':2}):
            with self.assertRaises(ValueError):check('vision.input_quant',dict(e,semantic_reference=dict(r,**changes)),required=True)

    def record(self):
        return dict(schema='dcat.b3.semantic.v1',status='SEMANTIC_SCOPE_PASSED',scope='uniform_integer',
            reference_dtype='CPU_float64',scale_ulp_limit=2,normalized_ulp_limit=4,quantization_level_limit=1,
            rounding='nearest',lo=-128,hi=127,elements=16,boundary_differences=1,byte_gate_satisfied=False)

    def test_c23_missing_semantics_is_not_accepted(self):
        event=dict(counts=dict(eligible=1))
        with self.assertRaisesRegex(ValueError,'MISSING'):check('quant.saturation',event,required=True)
        self.assertIsNone(check('quant.saturation',event,required=False))
        self.assertIsNone(check('norm.output_gain',event,required=True))

    def test_wider_bounds_wrong_rounding_and_byte_bypass_rejected(self):
        event=dict(counts=dict(eligible=1),semantic_reference=self.record())
        self.assertEqual(check('quant.saturation',event,required=True),self.record())
        for key,value in [('scale_ulp_limit',3),('normalized_ulp_limit',5),('quantization_level_limit',2),('byte_gate_satisfied',True),('rounding','floor'),('hi',128)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                check('quant.saturation',dict(event,semantic_reference=dict(self.record(),**{key:value})),required=True)

    def test_float8_cannot_reuse_integer_receipt(self):
        with self.assertRaisesRegex(ValueError,'SCOPE'):
            check('kv.key_quant.fp8_coarse.token_post',dict(counts=dict(eligible=1),semantic_reference=self.record()),required=True)
