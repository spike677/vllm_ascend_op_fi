import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dcatpfi_tools.position_groups import review,ownership


def sample(n):
    splits=[(29*i)//n for i in range(n+1)]
    return [dict(rank=r,geometry=dict(rank=r,world=n,tp=list(range(n)),ep=list(range(n)),dp=[r],pp=[r],
       vocab_shards={'lm_head':splits[r:r+2]})) for r in range(n)]

class TestParallel(unittest.TestCase):
    def test_ownership(self):
        for n in (4,8):
            rows=sample(n)
            ranks=ownership('b3.row12.vocabulary_collapse',rows,'lm_head')
            self.assertEqual([k for k,v in ranks.items() if v], [1] if n==4 else [3])
            self.assertEqual(sum(ownership('b3.row12.vocabulary_collapse',rows,'lm_head',(6,7,8)).values()),2)
            self.assertEqual(sum(ownership('generic.activation.zero',rows).values()),n)
    def test_missing(self):
        for n in (4,8):
            rows=sample(n)
            self.assertRaisesRegex(ValueError,'RANK_SET',review,rows[:-1])
            self.assertRaisesRegex(ValueError,'RANK_SET',review,rows[:-1]+rows[:1])
            rows[1]['geometry']['vocab_shards']['lm_head'][0]+=1
            self.assertRaisesRegex(ValueError,'VOCAB_GAP',review,rows)
    def test_conflicts(self):
        rows=sample(8)
        rows[1]['geometry']['ep']=[1]
        self.assertRaisesRegex(ValueError,'GROUP_DRIFT',review,rows)
        self.assertRaisesRegex(ValueError,'TOKEN_WITHOUT_OWNER',ownership,'b3.row12.vocabulary_collapse',sample(8),'lm_head',(29,))
if __name__=='__main__':unittest.main()
