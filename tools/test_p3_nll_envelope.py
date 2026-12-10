import copy,unittest
from p3_nll_envelope import calibrate,assess

def rows(value,second=1.):
    return [dict(question=q,position=0,token_id=42,prefix_sha256=str(q),score=dict(status='FINITE',logprob=-v),rank_scores=[{'rank':0},{'rank':1}]) for q,v in enumerate((value,second))]

class Tests(unittest.TestCase):
    def envelope(self):return calibrate([rows(i%2+1) for i in range(32)],{'boot':'one','manifest':'fixed'})
    def check(self,samples,phase='restored',**kw):
        return assess(samples,self.envelope(),{'boot':'one','manifest':'fixed'},phase=phase,internal_checks_passed=kw.get('internal',True))
    def test_per_request_not_aggregate(self):
        self.assertFalse(self.check([rows(1.,2.)]*3)['passed'])
        self.assertTrue(self.check([rows(1.5)]*3)['passed'])
    def test_effect_requires_three_same_direction_outside(self):
        self.assertTrue(self.check([rows(4.)]*3,'fault')['passed'])
        self.assertFalse(self.check([rows(4.),rows(1.),rows(4.)],'fault')['passed'])
    def test_zero_width_exact(self):
        self.assertFalse(self.check([rows(1.,1.0000001)]*3)['passed'])
    def test_missing_rank_prefix_and_nonfinite(self):
        for key in ('rank','prefix','nonfinite'):
            r=rows(1.)
            if key=='rank':r[0]['rank_scores'].pop()
            if key=='prefix':r[0]['prefix_sha256']='changed'
            if key=='nonfinite':r[0]['score']['logprob']=float('nan')
            with self.assertRaises(ValueError):self.check([r]*3)
    def test_identity_hash_and_internal_proof(self):
        with self.assertRaisesRegex(ValueError,'INTERNAL'):self.check([rows(1.)]*3,internal=False)
        e=self.envelope();e['requests']['[0,null]']['max_delta_nll']=999
        with self.assertRaisesRegex(ValueError,'SHA'):assess([rows(1.)]*3,e,{},phase='restored',internal_checks_passed=True)
        with self.assertRaisesRegex(ValueError,'IDENTITY'):assess([rows(1.)]*3,self.envelope(),{},phase='restored',internal_checks_passed=True)

if __name__=='__main__':unittest.main()
