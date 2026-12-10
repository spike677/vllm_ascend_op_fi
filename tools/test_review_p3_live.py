import copy
import unittest
from review_p3_live import review_positions

class ReviewTests(unittest.TestCase):
    def fixture(self):
        bindings={'results':[{'rank':i,'ok':True,'value':{'targets':[{'site':'x'}]}} for i in range(2)]}
        reply=dict(exit_code=0,code='P3_ROLE_VALIDATED',recovery_proven=True,recovery_required=False,
            positions=[dict(rank=i,site='x',applied=1,consumed=1,failed=0,binding_progress='validated',
                reason=None,recovery_proven=True,guarded_nonowner=False,value_changed=True) for i in range(2)])
        return reply,bindings
    def test_real_coverage(self):
        r,b=self.fixture();self.assertEqual(review_positions(r,b,'quant'),2)
        r['positions'].pop()
        with self.assertRaisesRegex(AssertionError,'TARGET_COVERAGE'):review_positions(r,b,'quant')
    def test_failures_cannot_hide_in_pass_flag(self):
        for key,value in [('applied',0),('consumed',0),('failed',1),('value_changed',False),('recovery_proven',False)]:
            r,b=self.fixture();r['positions'][0][key]=value
            with self.assertRaises(AssertionError):review_positions(r,b,'quant')
    def test_nonowner_only_weights(self):
        r,b=self.fixture();r['positions'][0].update(applied=0,guarded_nonowner=True,value_changed=False)
        self.assertEqual(review_positions(r,b,'weight'),2)
        with self.assertRaisesRegex(AssertionError,'INVALID_NONOWNER'):review_positions(r,b,'kv')

if __name__=='__main__':unittest.main()
