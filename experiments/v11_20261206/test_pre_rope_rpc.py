import unittest
from types import SimpleNamespace as NS
from demoncat.runtime.vllm_ascend.worker_extension.v11_contract_extension import V11ContractExtension


class PreRopeRPCTests(unittest.TestCase):
    def test_only_phase_is_accepted_and_external_proofs_are_rejected(self):
        calls=[];p=NS(observer=None,begin=lambda phase,**kw:calls.append((phase,kw)) or {'capture':True})
        r=NS(rank=0,kv_backend_contracts=p,audit=lambda:{'recovery_required':False})
        ext=V11ContractExtension();ext._b3_runtime=lambda:r
        out=ext.demoncat_b3('pre_rope_contract_start',{'phase':'baseline'})
        self.assertTrue(out['ok']);self.assertEqual(calls,[('baseline',{'pre_rope':True})])
        for action,payload in [('pre_rope_contract_start',{'phase':'baseline','proof':'PASS'}),
                ('pre_rope_contract_bind',{'proof':'PASS'}),('pre_rope_contract_review',{'sources':[]})]:
            self.assertFalse(ext.demoncat_b3(action,payload)['ok'])
        self.assertEqual(len(calls),1)

    def test_foreign_active_capture_is_not_replaced(self):
        r=NS(rank=0,kv_backend_contracts=NS(observer=object()),audit=lambda:{'recovery_required':False})
        ext=V11ContractExtension();ext._b3_runtime=lambda:r
        self.assertFalse(ext.demoncat_b3('pre_rope_contract_start',{'phase':'baseline'})['ok'])
