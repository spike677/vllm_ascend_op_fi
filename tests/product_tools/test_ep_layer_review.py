"""A valid product summary need not be a full per-step acceptance record."""
import unittest
from unittest.mock import patch

from fault_injection.b3 import service_expert_join, service_expert_layers
from tools.service_validation import ep_layer_review as review
import test_ep_layers as fixtures


class DetailedReplay(unittest.TestCase):
    def replay(self,detail,limit):
        with patch.object(service_expert_join,'SAMPLE_STEPS',limit):
            reports,layout=fixtures.RunningSteps.forward(2,detail)
        args=dict(k=2,epoch=reports[0]['epoch'],mode='transfer',paths=reports[0]['paths'])
        joined=service_expert_layers.layer_packets(reports,layout,layout.members,**args)
        self.assertEqual(joined[0]['attempts']['hits'],4)
        return review.replay(review.canonical(joined),layout.members,layout,**args)

    def test_no_detail_or_only_prefix_is_incomplete_evidence(self):
        for detail,reason in ((False,'MISSING'),(True,'TRUNCATED')):
            with self.subTest(detail=detail), self.assertRaisesRegex(
                    ValueError,'EP_DETAIL_'+reason+'.*DCAT_EP_DETAIL=acceptance'):
                self.replay(detail,1)

    def test_full_detail_replays_both_steps(self):
        self.assertEqual(len(self.replay(True,2)[0][0]),2)
