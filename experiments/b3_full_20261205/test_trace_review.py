import copy,unittest
import torch
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from trace_review import review_pages,review_group,digest


class ReviewTests(unittest.TestCase):
    def trace(self,rank=0):
        trace=AcceptanceTrace(mode='acceptance',rank=rank,owner='o',generation=1,recipe_sha256='a'*64)
        for i in range(3):
            x=torch.tensor([1.,-0.]);event=trace.begin(site='layer',frame=i,request_ids=['r'],eligible=True)
            trace.prepare(event,x,x*2,x*2);trace.applied(event);trace.consumed(event,'actual_mm')
            trace.restored(event,x,boundary='standard_restore')
        return trace

    def pages(self,trace):return [trace.page(0,2),trace.page(2,2)]

    def reseal(self,pages):
        summary=pages[0]['summary'];doc={k:v for k,v in summary.items() if k not in ('sha256','event_count')}
        doc['events']=[r for p in pages for r in p['events']];summary['sha256']=digest(doc)
        for p in pages:p['summary']=copy.deepcopy(summary)

    def test_four_rank_verified_but_not_qualified(self):
        traces={r:self.trace(r) for r in range(4)}
        result=review_group({r:self.pages(t) for r,t in traces.items()},expected_identities={r:t.identity for r,t in traces.items()})
        self.assertEqual(result['status'],'GROUP_TRACES_VERIFIED');self.assertFalse(result['qualification_granted'])

    def test_missing_rank_changed_owner_and_missing_page_reject(self):
        trace=self.trace();pages=self.pages(trace)
        with self.assertRaisesRegex(ValueError,'GROUP_RANKS'):
            review_group({0:pages},expected_identities={0:trace.identity,1:self.trace(1).identity})
        with self.assertRaisesRegex(ValueError,'IDENTITY'):
            review_pages(pages,expected_identity=dict(trace.identity,owner='other'))
        with self.assertRaisesRegex(ValueError,'NEXT_CURSOR'):
            review_pages(pages[:1],expected_identity=trace.identity)

    def test_resealed_forged_counts_reader_and_recovery_are_rejected(self):
        for field in ('counts','readers','recovery','reference'):
            trace=self.trace();pages=self.pages(trace);event=pages[0]['events'][0]
            if field=='counts':event['counts']['consumed']=0
            elif field=='readers':event['readers']=[]
            else:event[field]['logical_sha256']='f'*64
            self.reseal(pages)
            with self.assertRaises(ValueError):review_pages(pages,expected_identity=trace.identity)

    def test_zero_owner_rank_requires_separate_group_ownership_review(self):
        good=self.trace(0);zero=AcceptanceTrace(mode='acceptance',rank=1,owner='o',generation=1,recipe_sha256='a'*64)
        zero.begin(site='lm_head',frame=0,request_ids=['@control/enable'],eligible=False,reason='VOCABULARY_NOT_OWNED')
        result=review_group({0:self.pages(good),1:[zero.page()]},expected_identities={0:good.identity,1:zero.identity})
        self.assertIn('group_ownership',result['ranks'][1]['remaining_checks'])
        with self.assertRaisesRegex(ValueError,'GROUP_NO_CHANGE'):
            review_group({1:[zero.page()]},expected_identities={1:zero.identity})
