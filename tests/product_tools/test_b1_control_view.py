import copy,json,unittest
from b1_control_view import cli_view

class ControlView(unittest.TestCase):
    def test_large_site_evidence_preserves_state_counts_and_original(self):
        counts=dict(observed=2,eligible=2,attempted=2,applied=2,changed=1,consumed=2,restored=2,failed=0)
        original=dict(schema='demoncat.product.cli.v1',exit_code=0,mechanism='fixture',
            result=dict(enabled=True,requests=[dict(request_id='r1',ranks=[dict(rank=i,coverage=counts,sites=[dict(data='x'*1000000)],norm_variance_effect=dict(records=['x'*1000000])) for i in (0,1)])],
                        recovery_required=False))
        before=copy.deepcopy(original);ref=dict(path='/evidence/calls.jsonl',sha256='a'*64,byte_offset=12,bytes=2000000)
        view=cli_view(original,ref)
        self.assertEqual(original,before);self.assertLess(len(json.dumps(view)),5000)
        self.assertEqual(view['exit_code'],0);self.assertFalse(view['result']['recovery_required'])
        for row in view['result']['requests'][0]['ranks']:
            self.assertEqual(row['coverage'],counts);self.assertEqual(row['sites']['count'],1)
        self.assertEqual(view['evidence_view']['original'],ref)
    def test_failure_and_recovery_decisions_remain_explicit(self):
        original=dict(exit_code=5,error='FAILURE',recovery_required=True,recovery=dict(bytes_restored=False,resources_zero=False,canary_exact=False))
        view=cli_view(original,{})
        for key,value in original.items():self.assertEqual(view[key],value)
