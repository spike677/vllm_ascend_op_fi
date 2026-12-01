import unittest,torch
from kv_byte_audit import KVByteAudit
from review_kv import non_target_proven

class ByteAuditTests(unittest.TestCase):
    def test_exact_byte_proof_includes_nan_bytes_and_excludes_only_target(self):
        k=torch.ones(3,4,2,2,dtype=torch.bfloat16);v=k.clone();v[2,3]=float('nan')
        a=KVByteAudit(k,v,[(1,0,2)],[],held_bytes=12,new_bytes=16,maximum_bytes=1024)
        k[1,:2]=7;r=a.finish()
        self.assertEqual(r['compared_bytes'],[80,96]);self.assertEqual(r['total_reserved_bytes'],220)
        self.assertTrue(non_target_proven(dict(non_target_byte_audit=r)))
    def test_outside_key_or_value_change_fails_and_budget_fails_before_clone(self):
        for kind in ['key','value']:
            k=torch.ones(3,4,2,2,dtype=torch.bfloat16);v=k.clone()
            a=KVByteAudit(k,v,[(1,0,2)],[],held_bytes=0,new_bytes=16,maximum_bytes=1024)
            (k if kind=='key' else v)[2,3,0,0]=8
            with self.assertRaisesRegex(RuntimeError,'BYTE_MISMATCH'):a.finish()
        with self.assertRaisesRegex(RuntimeError,'BUDGET'):KVByteAudit(k,v,[],[],held_bytes=0,new_bytes=0,maximum_bytes=100)
        self.assertFalse(non_target_proven({}));self.assertFalse(non_target_proven({'non_target_byte_audit':{}}))

if __name__=='__main__':unittest.main()
