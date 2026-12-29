"""An equal number of excess routes does not certify the right coordinates."""
from unittest import TestCase

from ep_order import step_control, contrast
from ep_observation_review import one
from test_ep_permutation import sample


class OrderTests(TestCase):
    def test_same_count_different_destinations(self):
        a = step_control(*sample())
        b = step_control(*sample(reverse=False))
        self.assertEqual(a['excess'],b['excess'])
        self.assertNotEqual(a['selected_sha256'],b['selected_sha256'])
        self.assertEqual(a['source_order'],dict(affected=1,missed=1,unrelated=1))
        self.assertEqual(a['idle_destination'],8)

    def test_capacity_is_global(self):
        routes = [(0,0,7,1),(1,0,7,0)]
        coordinates, result = contrast(routes,1,256,1)
        self.assertEqual(coordinates,{(0,0)})
        self.assertEqual(result['split'],dict(affected=0,missed=1,unrelated=0))

    def test_tie_and_different_local_targets(self):
        routes = [(0,0,7,9),(1,0,7,4),(2,0,5,8),(3,0,5,7)]
        coordinates, result = contrast(routes,2,256,1)
        self.assertEqual(result['local_targets'],[7,5])
        self.assertEqual(result['expert'],5)
        self.assertEqual(coordinates,{(2,0)})
        self.assertEqual(result['split']['unrelated'],1)

    def test_stale_permutation(self):
        rows, step, owners = sample()
        one(rows[0]['events'],'token_dispatch')['expanded_digest'] = None
        with self.assertRaisesRegex(ValueError,'EP_CONTROL_IDS'):
            step_control(rows, step, owners)

    def test_false_positive_on_nonowner(self):
        rows, step, owners = sample()
        one(rows[0]['events'],'npu_moe_token_unpermute')['effective'][0][4]=True
        with self.assertRaisesRegex(ValueError,'EP_CONTROL_READER'):
            step_control(rows, step, owners)

    def test_duplicate_slot(self):
        with self.assertRaisesRegex(ValueError,'EP_SLOT_COLLISION'):
            contrast([(0,0,0,2),(1,0,0,2)],1,256,1)
