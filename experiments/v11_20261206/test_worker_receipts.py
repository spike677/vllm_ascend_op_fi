import unittest
from dcatpfi_tools.b3_worker_receipts import summarize

class WorkerReceiptTests(unittest.TestCase):
    def test_actual_noncontiguous_participant_set(self):
        members=(2,4,6,8)
        rows=[dict(rank=r,ok=True,value=dict(owner=None,recovery_required=False,pending=0)) for r in members]
        summary=summarize(rows,members,phase='clean')
        self.assertTrue(summary['complete']);self.assertFalse(summary['recovery_proven'])
        rows.pop();rows[0]['value']['owner']='other';rows[1]['value']['pending']=1
        rows[2].update(ok=False,code='RESTORE_FAILED')
        summary=summarize(rows,members,phase='clean')
        self.assertEqual(summary['missing_workers'],[8]);self.assertEqual(summary['still_enabled_workers'],[2])
        self.assertEqual(summary['pending_cleanup_workers'],[4]);self.assertEqual(summary['failed_workers'],[6])
        self.assertFalse(summary['complete'])
    def test_duplicate_and_foreign_receipt_do_not_fill_gap(self):
        s=summarize([dict(rank=r,ok=True) for r in (0,1,1,7)],(0,1,2,3),phase='bind')
        self.assertEqual(s['missing_workers'],[2,3]);self.assertEqual(s['duplicate_workers'],[1]);self.assertEqual(s['unexpected_workers'],[7])
        self.assertFalse(s['complete'])
