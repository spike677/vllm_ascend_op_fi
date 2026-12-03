import json,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as N
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.admission import partition
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.extension import configure_qwen38_bootstrap
from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import configure_deployment_acceptance

class CandidateTP(unittest.TestCase):
    def test_49_tp4_reference_reviews_are_explicitly_unavailable(self):
        path=Path(__file__).resolve().parents[2]/'releases/blue-q38-a2-v1-p5-b1-20261203/registration/formal-registry.json'
        reviews=json.loads(path.read_bytes())['technical_review']
        def assess(n):
            mismatch=reviews[n]['constraints']['tp']!=4
            return {'technical':{'applicable':not mismatch,'reasons':['TECHNICAL_CONSTRAINT_MISMATCH:tp'] if mismatch else []}}
        available,closed=partition(list(reviews),dict(tp=4,eager=True,max_num_seqs=1),assess)
        self.assertEqual(available,[]);self.assertEqual(len(closed),49)
        self.assertTrue(all('TP_NOT_VALIDATED' in r['reasons'] and not r['qualification_granted'] for r in closed.values()))
    def test_one_refusal_does_not_disable_an_independently_reviewed_item(self):
        reports={'no':{'technical':{'applicable':False,'reasons':['TECHNICAL_CONSTRAINT_MISMATCH:tp']}},
                 'reviewed':{'technical':{'applicable':True,'reasons':[]}}}
        yes,no=partition(list(reports),dict(tp=4,eager=True),reports.get)
        self.assertEqual(yes,['reviewed']);self.assertEqual(list(no),['no'])
    def test_tp2_legacy_serial_unchanged_and_missing_tp_refused(self):
        self.assertEqual(partition(['x'],dict(tp=2,eager=True,max_num_seqs=1),lambda _:None),(['x'],{}))
        for actual in (dict(tp=4,eager=True,max_num_seqs=1),dict(eager=True,max_num_seqs=1),dict(tp=2,eager=False,max_num_seqs=1)):
            self.assertEqual(partition(['x'],actual,lambda _:None)[0],[])
    def test_tp4_bootstrap_keeps_worker_alive_with_no_sites_or_permit(self):
        w=N(rank=3,model_runner=N(model=N()))
        auth=configure_deployment_acceptance(w,source='BLUE_COMBINATION',authorize_operator=lambda p,a:p=='trusted')
        options=dict(mechanisms=['external.row2_faulty_requant'],censuses=[],canary_tokens=[1,2],native_library=None,native_sha256=None)
        with patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance.observe_deployment',return_value=dict(tp=4,eager=True,max_num_seqs=1)):
            result=configure_qwen38_bootstrap(w,authority=auth,operator='trusted',options=options)
        self.assertEqual(result['mechanisms'],[]);self.assertEqual(result['registrations'],[])
        self.assertFalse(w._demoncat_worker_fault_runtime._leases or w._demoncat_worker_fault_runtime._tenants)
        self.assertFalse(hasattr(w,'_v2_active_kv_provider'))
        self.assertIn('TP_NOT_VALIDATED',result['unavailable']['external.row2_faulty_requant']['reasons'])

if __name__=='__main__':unittest.main()
