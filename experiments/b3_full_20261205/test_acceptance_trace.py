import unittest
import torch
from fault_injection.b3.acceptance_trace import AcceptanceTrace,tensor_record


class TraceTests(unittest.TestCase):
    def make(self,**kw):
        return AcceptanceTrace(mode='acceptance',rank=1,owner='one',generation=2,recipe_sha256='a'*64,**kw)

    def test_actual_transitions_reader_count_and_byte_recovery(self):
        trace=self.make();before=torch.tensor([1.,-0.,float('nan')]);changed=before.clone();changed[0]=2
        event=trace.begin(site='layer',frame=3,request_ids=['one','two'],eligible=True)
        trace.prepare(event,before,changed,changed.clone())
        self.assertFalse(trace.document()['complete'])
        trace.applied(event)
        trace.consumed(event,'aten::mm');trace.consumed(event,'aten::mm')
        trace.restored(event,before,boundary='private replacement released after real reader')
        doc=trace.document();self.assertTrue(doc['complete']);self.assertFalse(doc['qualification_granted'])
        self.assertEqual(doc['counts']['consumed'],1);self.assertEqual(doc['events'][0]['reader_calls'],2)
        self.assertEqual(doc['events'][0]['request_ids'],['one','two'])

    def test_oracle_mismatch_cannot_be_applied_and_first_failure_preserved(self):
        trace=self.make();x=torch.ones(2);i=trace.begin(site='layer',frame=1,request_ids=['one'],eligible=True)
        with self.assertRaisesRegex(ValueError,'REFERENCE_MISMATCH'):trace.prepare(i,x,x*2,x*3)
        with self.assertRaisesRegex(ValueError,'APPLY_ORDER'):trace.applied(i)
        trace.fail(i,'later');self.assertEqual(trace.events[i]['first_failure'],'REFERENCE_MISMATCH')
        self.assertFalse(trace.document()['complete'])

    def test_missing_consumer_signed_zero_and_capacity_fail_closed(self):
        trace=self.make(capacity=1);x=torch.tensor([-0.]);i=trace.begin(site='layer',frame=1,request_ids=['one'],eligible=True)
        trace.prepare(i,x,x+1,x+1);trace.applied(i)
        with self.assertRaisesRegex(ValueError,'RESTORE_ORDER'):trace.restored(i,x,boundary='clean')
        trace.consumed(i,'read')
        with self.assertRaisesRegex(ValueError,'RESTORE_MISMATCH'):trace.restored(i,torch.tensor([0.]),boundary='clean')
        with self.assertRaisesRegex(ValueError,'CAPACITY'):trace.begin(site='other',frame=2,request_ids=['two'],eligible=True)
        self.assertTrue(trace.document()['capacity_exhausted']);self.assertFalse(trace.document()['complete'])

    def test_daily_and_unexplained_zero_eligibility_are_not_acceptance(self):
        self.assertEqual(tensor_record(torch.tensor(1.))['logical_bytes'],4)
        with self.assertRaisesRegex(ValueError,'ACCEPTANCE_ONLY'):
            AcceptanceTrace(mode='daily',rank=0,owner='one',generation=1,recipe_sha256='a'*64)
        trace=self.make()
        with self.assertRaisesRegex(ValueError,'SKIP_REASON'):
            trace.begin(site='head',frame=1,request_ids=['one'],eligible=False)
        trace.begin(site='head',frame=1,request_ids=['one'],eligible=False,reason='target vocabulary belongs to other rank')
        self.assertTrue(trace.document()['complete']);self.assertFalse(trace.document()['qualification_granted'])

    def test_pages_do_not_duplicate_events_or_hide_invalid_cursors(self):
        trace=self.make()
        for i in range(3):trace.begin(site='head',frame=i,request_ids=['one'],eligible=False,reason='non-owner rank')
        first=trace.page(0,2);second=trace.page(first['next_cursor'],2)
        self.assertEqual([r['sequence'] for r in first['events']+second['events']],[0,1,2])
        self.assertIsNone(second['next_cursor']);self.assertNotIn('events',second['summary'])
        for cursor,limit in ((-1,1),(4,1),(True,1),(0,129)):
            with self.assertRaisesRegex(ValueError,'CURSOR_RANGE'):trace.page(cursor,limit)


if __name__=='__main__':unittest.main()
