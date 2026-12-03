import json, sys, tempfile, unittest
from pathlib import Path
from copy import deepcopy
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools/overnight_20261203'))
from review_range import review


class RefusalReviewTests(unittest.TestCase):
    def fixture(self):
        response={'choices':[{'text':'healthy'}]}
        return dict(mechanism='external.row6_rope_clip4096',scenario={'name':'long_prompt','concurrency':1},
                    status='STRUCTURED_ENABLE_REFUSAL',ended_at=1,
                    enable=dict(exit_code=4,refusal_codes=['DEPLOYMENT_REFUSED'],refusals=[dict(rank=r,code='DEPLOYMENT_REFUSED') for r in (0,1)]),
                    baseline=response,off=response,baseline_health=response,health=response,
                    audit=[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)],
                    readiness_after_clean=dict(ready=True,recovery_required=False))

    def check(self, row):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'result.json';p.write_text(json.dumps(row))
            return review(p)

    def test_refusal_is_reviewed_without_claiming_an_effect(self):
        result=self.check(self.fixture())
        self.assertEqual(result['review'],'OBSERVATION_REVIEWED')
        self.assertEqual(result['observation_kind'],'STRUCTURED_REFUSAL_NO_INJECTION')
        self.assertEqual(result['effects'],[])
        self.assertFalse(result['qualification_granted'])

    def test_missing_rank_unknown_code_and_dirty_resources_cannot_pass(self):
        variants=[]
        row=self.fixture();row['enable']['refusals'].pop();variants.append(row)
        row=self.fixture();row['enable']['refusals'][1]['code']='OTHER';variants.append(row)
        row=self.fixture();row['audit'][1]['bindings']=1;variants.append(row)
        row=self.fixture();row['readiness_after_clean']['recovery_required']=True;variants.append(row)
        for row in variants:
            self.assertEqual(self.check(row)['review'],'ISSUES_RECORDED')

if __name__=='__main__':unittest.main()
