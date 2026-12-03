import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tools/overnight_20261203'),str(ROOT/'experiments/worker_core_v11_20261118'),str(ROOT/'src')]
from range_probe import visual_payload
from range_cases import choices
from review_range import norm

class VisualRangeContract(unittest.TestCase):
    def test_chat_logprobs_uses_boolean_and_top_count(self):
        settings=dict(logprobs=5,temperature=0,seed=42,max_tokens=256)
        payload=visual_payload('describe','data:image/png;base64,AA==',settings)
        self.assertIs(payload['logprobs'],True)
        self.assertEqual(payload['top_logprobs'],5)
        self.assertEqual(payload['max_tokens'],256)
        self.assertEqual(settings['logprobs'],5)
        self.assertEqual(payload['messages'][0]['content'][0]['type'],'image_url')

    def test_chat_answer_is_part_of_effect_and_recovery_comparison(self):
        baseline=dict(choices=[dict(message=dict(role='assistant',content='correct'),finish_reason='length')])
        changed=dict(choices=[dict(message=dict(role='assistant',content='wrong'),finish_reason='length')])
        self.assertNotEqual(choices(baseline),choices(changed))
        self.assertNotEqual(norm(baseline),norm(changed))

if __name__=='__main__':unittest.main()
