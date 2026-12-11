import copy
import unittest
from review_m3_shared import review


def fixture():
    context=dict(owner='owner1',generation=1,frame=1,producer='layer.qkv')
    sites=['layer.qkv','layer.indexer']
    events=[dict(context,kind='shared_prepared_produced',consumers=sites,rows=16),
            dict(context,kind='shared_prepared_consumed',consumer=sites[0],rows=16,consumers={sites[0]:1},complete=False),
            dict(context,kind='shared_prepared_consumed',consumer=sites[1],rows=8,consumers={s:1 for s in sites},complete=True)]
    value=dict(execution_paths=dict(events=events,events_total=3,quant_paths={s:dict(Prepared=dict(calls=1,applied=1,consumed=1,failed=0)) for s in sites}),
               targets=[dict(name=s,applied=1,consumed=1,failed=0) for s in sites],audit=dict(pending=0))
    return dict(exit_code=0,recovery_proven=True,recovery_required=False,inject=dict(ranks=[dict(rank=r,ok=True,value=copy.deepcopy(value)) for r in (0,1)]))


class SharedReviewTests(unittest.TestCase):
    def test_two_real_readers(self):
        result=review(fixture(),[0,1])
        self.assertEqual([r['consumer_calls'] for r in result['ranks']],[2,2])
        self.assertFalse(result['qualification_granted'])

    def test_rejects_partial_or_mismatched_evidence(self):
        mutations=[
            lambda v:v['execution_paths'].__setitem__('events_total',129),
            lambda v:v['execution_paths']['events'].pop(),
            lambda v:v['execution_paths']['events'][2].__setitem__('frame',2),
            lambda v:v['execution_paths']['events'][2].__setitem__('owner','other'),
            lambda v:v['execution_paths']['events'][2]['consumers'].__setitem__('layer.indexer',2),
            lambda v:v['execution_paths']['quant_paths']['layer.indexer']['Prepared'].__setitem__('consumed',0),
            lambda v:v['audit'].__setitem__('pending',1),
            lambda v:v['execution_paths']['events'][2].__setitem__('rows',17),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                data=fixture();mutate(data['inject']['ranks'][1]['value'])
                with self.assertRaises(AssertionError):review(data,[0,1])

    def test_requires_all_ranks_and_clean(self):
        for key,value in [('exit_code',5),('recovery_proven',False),('recovery_required',True)]:
            data=fixture();data[key]=value
            with self.assertRaises(AssertionError):review(data,[0,1])
        with self.assertRaises(AssertionError):review(fixture(),[0,1,2])

    def test_injection_only_cannot_claim_recovery(self):
        data=fixture();data.update(exit_code=5,recovery_proven=False,recovery_required=True)
        result=review(data,[0,1],injection_only=True)
        self.assertEqual(result['status'],'INJECTION_PROVEN_RECOVERY_UNPROVEN')
        self.assertFalse(result['recovery_proven'])
        data['inject']['exit_code']=5
        with self.assertRaisesRegex(AssertionError,'INJECTION_FAILED'):review(data,[0,1],injection_only=True)


if __name__=='__main__':unittest.main()
