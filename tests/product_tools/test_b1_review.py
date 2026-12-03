import copy,json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from review_b1 import check_control_calls

class ControlReview(unittest.TestCase):
    def fixture(self):
        counts=dict(observed=2,eligible=2,attempted=2,applied=2,changed=1,consumed=2,restored=2,failed=0)
        workers=[dict(worker=dict(rank=i),response=dict(provider_state=dict(coverage=counts),recovery_required=False)) for i in (0,1)]
        recovery=dict(bytes_restored=True,resources_zero=True,canary_exact=True,restored=True)
        return dict(session='fixture',request=dict(action='disable'),response=dict(exit_code=0,recovery=dict(recovery=recovery,cleanup=dict(disable=workers))))
    def run_check(self,rows):
        with TemporaryDirectory() as d:
            Path(d,'product-calls.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            return check_control_calls(d)
    def test_changed_may_be_lower_than_applied(self):
        row=self.fixture();self.assertEqual(len(self.run_check([row,row])),2)
    def test_missing_rank_and_failed_recovery_are_rejected(self):
        for kind in ('rank','recovery','consumer'):
            row=self.fixture()
            if kind=='rank':row['response']['recovery']['cleanup']['disable'].pop()
            elif kind=='recovery':row['response']['recovery']['recovery']['canary_exact']=False
            else:row['response']['recovery']['cleanup']['disable'][0]['response']['provider_state']['coverage']['consumed']=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):self.run_check([row,row])
    def test_ordinary_request_counters(self):
        row=self.fixture();status=row['response']['recovery'];requests=[]
        for worker in status['cleanup']['disable']:
            requests.append(dict(rank=worker['worker']['rank'],coverage=worker['response']['provider_state'].pop('coverage')))
        status['requests']=[dict(ranks=requests)]
        self.assertEqual(self.run_check([row,row])[0]['ranks'][1]['coverage']['applied'],2)
