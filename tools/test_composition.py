import copy,unittest
from framework_analysis.composition import CONDITIONS,assess,assess_all

class CompositionTests(unittest.TestCase):
    def fixture(self):
        evidence=[dict(path='review.json',sha256='a'*64)]
        fault=dict(public_name='norm.output',internal_name='norm.out',
            composition_patterns=[dict(adapter='norm',pattern='add_norm')],
            conditions={key:dict(state='MATCHED',evidence=evidence) for key in CONDITIONS},
            unresolved_dynamic_branches=[])
        return fault,{'norm':dict(declared_patterns=['plain_norm','add_norm'])}
    def test_static_success_never_grants_open(self):
        fault,adapters=self.fixture();r=assess(fault,adapters)
        self.assertTrue(r['eligible_for_role_trial']);self.assertFalse(r['open'])
    def test_each_condition_required(self):
        fault,adapters=self.fixture()
        for key in CONDITIONS:
            with self.subTest(key=key):
                item=copy.deepcopy(fault);item['conditions'][key]['state']='UNKNOWN'
                self.assertIn(key,assess(item,adapters)['missing'])
    def test_known_components_unknown_combination_stays_closed(self):
        fault,adapters=self.fixture();fault['composition_patterns'][0]['pattern']='shared_norm'
        self.assertFalse(assess(fault,adapters)['eligible_for_role_trial'])
    def test_unknown_branch_only_blocks_affected_fault(self):
        fault,adapters=self.fixture();other=copy.deepcopy(fault);other['internal_name']='norm.other'
        other['unresolved_dynamic_branches']=['fused?']
        results=assess_all([fault,other],adapters)
        self.assertTrue(results[0]['eligible_for_role_trial']);self.assertFalse(results[1]['eligible_for_role_trial'])
    def test_no_evidence_and_duplicate_fault_rejected(self):
        fault,adapters=self.fixture();fault['conditions']['sharing']['evidence']=[]
        self.assertIn('sharing',assess(fault,adapters)['missing'])
        with self.assertRaises(ValueError):assess_all([fault,fault],adapters)

if __name__=='__main__':unittest.main()
