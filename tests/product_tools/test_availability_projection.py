import unittest
from dcatpfi_tools.availability_projection import project

def row(rank,configured=(),tp=4):
    names=['18.api_half','22.wrong_row']
    return dict(rank=rank,configured=list(configured),unavailable={n:dict(mechanism=n,status='MECHANISM_NOT_APPLICABLE',
        reasons=['TP_NOT_VALIDATED'],qualification_granted=False) for n in names if n not in configured})

class HostAvailability(unittest.TestCase):
    def project(self,rows,tp=4):return project(rows,mechanisms=['18.api_half','22.wrong_row'],tp=tp,model_ready=True)
    def test_tp4_empty_fault_inventory_does_not_hide_model_readiness(self):
        value=self.project([row(i) for i in range(4)])
        self.assertTrue(value['model_inference_ready']);self.assertFalse(value['fault_configuration_available'])
        self.assertEqual(value['unavailable_count'],2)
        self.assertTrue(all(r['status']=='MECHANISM_NOT_APPLICABLE' for r in value['items']))
    def test_one_available_item_does_not_open_other_items(self):
        value=self.project([row(i,['18.api_half']) for i in range(4)])
        self.assertEqual([r['status'] for r in value['items']],['LIVE_CAPABILITIES_REQUIRED','MECHANISM_NOT_APPLICABLE'])
        self.assertFalse(value['qualification_granted'])
    def test_missing_rank_is_not_treated_as_empty_inventory(self):
        with self.assertRaisesRegex(ValueError,'ALL_RANKS'):self.project([row(i) for i in range(3)])
    def test_rank_decision_disagreement_refused(self):
        with self.assertRaisesRegex(ValueError,'DECISION_MISMATCH'):self.project([row(0,['18.api_half'])]+[row(i) for i in range(1,4)])
    def test_unknown_or_omitted_name_refused(self):
        rows=[row(i) for i in range(4)];rows[0]['unavailable'].pop('22.wrong_row')
        with self.assertRaisesRegex(ValueError,'EXACT_COVERAGE'):self.project(rows)
    def test_tp2_existing_decisions_preserved_but_not_qualification(self):
        value=self.project([row(i,['18.api_half','22.wrong_row']) for i in range(2)],tp=2)
        self.assertEqual(value['configured_count'],2);self.assertFalse(value['qualification_granted'])
if __name__=='__main__':unittest.main()
