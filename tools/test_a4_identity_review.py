import unittest
from build_a4_identity_graphs import select
from build_a4_corrected_exclusions import decision


class ReviewTests(unittest.TestCase):
    def test_conditional_or_ambiguous_registration_cannot_choose_a_model(self):
        for candidates in ([],[dict(origin='ascend',conditions=['plugin_flag'])],
                           [dict(origin='ascend'),dict(origin='ascend')]):
            with self.assertRaises(ValueError):select(dict(candidates=candidates))
        chosen=dict(origin='ascend',implementation='actual.A')
        self.assertEqual(select(dict(candidates=[dict(origin='upstream',implementation='old.B'),chosen])),chosen)

    def test_unreviewed_roles_do_not_become_negative_predictions(self):
        for model in ('glm51','deepseek_v41'):
            for role in (('decoder.logits','decoder.lm_head','tp.collective_buffers') if model=='glm51' else ('tp.collective_buffers','future.role')):
                self.assertIsNone(decision(dict(id='not-reviewed',role=role,kind='unreviewed'),model,'026'))

    def test_visual_absence_and_incompatible_visual_operator_are_distinct(self):
        c=dict(id='visual',role='vision.patch_conv3d',kind='vision')
        self.assertEqual(decision(c,'glm51','026')[0],'ABSENT')
        self.assertEqual(decision(c,'deepseek_v41','qwen4')[0],'INCOMPATIBLE')

    def test_bf16_exclusion_does_not_relabel_v41_quantized_artifacts(self):
        c=dict(id='b3.row2.weight_requant',role='attention.output_projection',kind='weight')
        self.assertEqual(decision(c,'glm51','026')[0],'INCOMPATIBLE')
        self.assertEqual(decision(c,'deepseek_v41','qwen4')[0],'ADAPTER_MISSING')

    def test_v41_head_rejects_specific_state_adapter_not_bf16(self):
        result=decision(dict(id='b3.row12.vocabulary_zero',role='decoder.lm_head',kind='weight'),'deepseek_v41','qwen4')
        self.assertEqual(result[0],'ADAPTER_MISSING')
        self.assertIn('EngramModelState',result[2])


if __name__=='__main__':unittest.main()
