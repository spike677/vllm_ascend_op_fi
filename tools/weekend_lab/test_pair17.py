"""Negative review fixtures: preserve the observed row and do not accept cross-mechanism matches."""
import io,zipfile,unittest,json
from pack_pair17 import build
from review_dswin17 import verify_rope,verify_mass,verify_destination

class Pairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with zipfile.ZipFile(io.BytesIO(build())) as z:
            cls.records=json.loads(z.read('increment/test_paired.json'))
            cls.cases=json.loads(z.read('increment/v41.json'))['cases']
            cls.protocol=z.read('increment/pair_protocol17.py').decode()
    def test_lengths(self):
        self.assertEqual(len(self.cases),25)
        self.assertEqual({c['row'] for c in self.cases if len(c['request']['prompt'])!=64},{6})
        self.assertEqual(len(next(c for c in self.cases if c['row']==6)['request']['prompt']),4098)
        self.assertNotIn('test_paired',self.protocol)
    def test_real_pairs(self):
        for i in (6,15,22,26,28):
            r=self.records[str(i)]
            for x,c in zip(r['live'],r['control']):
                def verify(w):
                    if i==26:verify_destination(w,c,True)
                    elif i==28:verify_mass(w,c,True)
                    else:verify_rope(w,c,i,True)
                verify(x)
                for k,v in [('restored',False),('reads',0),('writes',0),
                            {6:('prefix',False),22:('used',[]),26:('redirected',False),28:('inverse',False),15:('detached',False)}[i]]:
                    with self.assertRaises(AssertionError):verify(dict(x,**{k:v}))
    def test_no_ambiguity(self):
        b=self.records['22']
        with self.assertRaises(AssertionError):verify_rope(b['live'][0],b['control'][0],6,True)
if __name__=='__main__':unittest.main()
