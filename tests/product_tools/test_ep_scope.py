"""Counterexamples to accepting a stale Worker or a partially visible service."""
from unittest import TestCase
from ep_scope import snapshot


class SiteScope(TestCase):
    def setUp(self):
        self.view = dict(bindings=False, qualification_granted=False, plugin=False,
                         control_enabled=False, sites=[
            dict(rank=i, boot=f'b{i}', run='s', stage='resolve', ok=True, engine=e,
                 sites={'r':dict(candidate_only=True, site='mlp', witness='digest',
                                 reason='DP2_READ_ONLY')}) for e,i in enumerate((9,2))])

    def parse(self):
        return snapshot(self.view, 's', {9:'b9',2:'b2'}, {9:0,2:1}, {'r'})

    def test_independent_engine_indexes(self):
        self.assertEqual(set(self.parse()),{9,2})
        self.view['sites'][1]['engine']=0
        with self.assertRaisesRegex(ValueError,'EP_SITE_ID'):
            self.parse()

    def test_stale(self):
        self.view['sites'][0]['boot']='different'
        with self.assertRaisesRegex(ValueError,'EP_SITE_ID'):
            self.parse()

    def test_duplicate(self):
        self.view['sites'][1]=self.view['sites'][0]
        with self.assertRaisesRegex(ValueError,'EP_SITE_ID'):
            self.parse()

    def test_permit(self):
        self.view['sites'][1]['sites']['r']['permit']='write'
        with self.assertRaisesRegex(ValueError,'EP_SITE_RESULT'):
            self.parse()

    def test_missing(self):
        self.view['sites'].pop()
        with self.assertRaisesRegex(ValueError,'EP_SITE_MODE'):
            self.parse()
