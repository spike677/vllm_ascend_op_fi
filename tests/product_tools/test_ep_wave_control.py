"""Ensure no-change controls and common-prefix scores cannot stand for write receipts."""
import math
import unittest

from tools.service_validation.ep_wave_control import aggregate,locate,triple


def sample(**overrides):
    row=dict(image=2,request='hash',prompt='prefix',tokens=[1,2,3,4],cached=0,
             logprob=[-.1,-.4,-.3,-.8],top5_finite=True)
    return dict(row,**overrides)


class Controls(unittest.TestCase):
    def test_common_prefix_excludes_fork_and_later_identical_tokens(self):
        a=sample()
        b=sample(tokens=[1,7,3,4],logprob=[-.2,-.9,-.8,-.7])
        c=sample(tokens=[1,2,9,4])
        match=triple([a,b,c])
        self.assertEqual((1,2,1),(match['on_first'],match['off_first'],match['scored_tokens']))
        z=aggregate([match,triple([a,a,a])])
        self.assertEqual((5,8,3),(z['effective'],z['requested'],z['diverged']))
        self.assertAlmostEqual(z['delta_nll'][0],.1/5)
        self.assertAlmostEqual(z['ppl_ratio'][0],math.exp(.1/5))

    def test_missing_and_empty_are_not_zero_scores(self):
        a=sample()
        invalid=triple([a,sample(logprob=[None,-.4,-.3,-.8]),a])
        fork=triple([a,a,sample(tokens=[3,2,3,4])])
        summary=aggregate([invalid,fork])
        self.assertNotIn('nll',summary)
        self.assertEqual((4,4),(summary['diverged'],summary['missing_or_nonfinite']))

    def test_prompt_and_cache_mismatch(self):
        a=sample()
        for change in (dict(prompt='other'),dict(cached=1),dict(image=3),dict(request='other')):
            with self.assertRaises(ValueError):
                triple([a,sample(**change),a])
            with self.assertRaises(ValueError):
                locate(triple([a,a,a]),[sample(**change)])

    def test_controls_retain_occurrence_not_causation(self):
        a=sample()
        b=sample(tokens=[7,2,3,4])
        result=locate(triple([a,a,b]),[a,b,b,a])
        self.assertEqual(result['matching_passes'],[[0,3],[0,3],[1,2]])
        self.assertEqual(result['distinct'],2)
        self.assertNotIn('recovery_proven',result)

    def test_control_without_a_versioned_plan_fails_before_staging(self):
        from tools.service_validation.build_dedicated import stage
        for invalid in (dict(route_control=True),dict(route_control='yes'),
                        dict(route_control=True,route_waves=True),
                        dict(route_control=True,route_waves=True,ep_routes=True,api_count=2)):
            with self.subTest(invalid=invalid),self.assertRaisesRegex(ValueError,'ROUTE_'):
                stage(None,None,**invalid)
