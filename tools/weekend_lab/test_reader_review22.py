"""Both streams of consumer proof must advance during each request wave."""
from copy import deepcopy
import unittest

from reader_review22 import increments


class ReaderProof(unittest.TestCase):
    def setUp(self):
        self.dispatch=dict(shared_eligible=True,hot=False,branch='direct_apply',fused=False)
        self.prior=dict(shared=3,index_after_restore=3,restore_checks=1,restored_rows=1)
        self.r=dict(dispatch=deepcopy(self.dispatch),mode='previous',first_failure=None,
                    recovery_required=False,rejected=0,missing=0,
                    readers_verified=dict(shared=5,index_after_restore=5,independent=2,
                                          index_independent=2,restore_checks=4,restored_rows=4))
        self.wave=dict(attempts=4,consumed=4,hits=2,failed=0,matched=True)

    def test_counters(self):
        result=increments(self.r,self.prior,self.wave,self.dispatch)
        self.assertEqual((result['restored_rows'],result['shared'],result['independent']),(3,2,2))

    def test_wrong_or_replayed_reader(self):
        for key,n in (('index_after_restore',4),('index_after_restore',6),('index_independent',1),
                      ('restored_rows',2),('restore_checks',3),('shared',2),('extra',1)):
            with self.subTest(key=key,n=n),self.assertRaises((RuntimeError,ValueError)):
                r=deepcopy(self.r)
                r['readers_verified'][key]=n
                increments(r,self.prior,self.wave,self.dispatch)

    def test_different_dispatch_or_unproven_bytes(self):
        for change in (dict(dispatch=dict(self.dispatch,hot=True)),dict(recovery_required=True),
                       dict(first_failure='QSA_SHARED_READER_MISSING')):
            with self.assertRaisesRegex((RuntimeError,ValueError),'READER_DISPATCH'):
                increments(dict(self.r,**change),self.prior,self.wave,self.dispatch)
        self.dispatch['shared_eligible']=False
        self.r['dispatch']=self.dispatch
        with self.assertRaisesRegex((RuntimeError,ValueError),'READER_PAIR'):
            increments(self.r,self.prior,self.wave,self.dispatch)


if __name__=='__main__':
    unittest.main()
