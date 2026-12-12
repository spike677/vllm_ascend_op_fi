import unittest
from trial_v4 import verify,NAMES

def sample(i):
    return dict(rank=i,owner='trial',recipe=dict(name=NAMES[0]),recipe_sha256='abc',generation=1,
                failure=None,requests=['one','two'],request_count=2,frame_count=8,
                targets=[dict(applied=8,consumed=8,failed=0,effect=[dict(changed_elements=9)])])

class Tests(unittest.TestCase):
    def setUp(self):
        self.rows={i:sample(i) for i in range(8)}
    def check(self):return verify(self.rows,'trial',NAMES[0],'abc')
    def test_good(self):self.assertEqual(self.check()[2],8)
    def test_failure_despite_top_level_ok(self):
        self.rows[0]['targets'][0].update(consumed=0,failed=8)
        with self.assertRaises(ValueError):self.check()
    def test_cross_rank(self):
        self.rows[2]['requests'].reverse()
        with self.assertRaises(ValueError):self.check()
    def test_partial(self):
        self.rows[4]['targets'][0].update(applied=7,consumed=7)
        with self.assertRaises(ValueError):self.check()
    def test_no_effect(self):
        self.rows[6]['targets'][0]['effect'][0]['changed_elements']=0
        with self.assertRaises(ValueError):self.check()

if __name__=='__main__':unittest.main()
