import copy,unittest
from batch_request_ids import resolve_ids

class Tests(unittest.TestCase):
    def fixture(self):
        ids=['cmpl-real-'+str(i)+'-'+format(i,'08x') for i in range(8)]
        e=dict(ranks=[dict(rank=r,ok=True,value=dict(requests={i:[] for i in reversed(ids)})) for r in (0,1)])
        return ids,e
    def test_choice_index_not_dictionary_order(self):
        ids,e=self.fixture();self.assertEqual(resolve_ids(e,'cmpl-real',[0,1]),ids)
    def test_missing_extra_duplicate_and_other_request_are_rejected(self):
        ids,e=self.fixture()
        for mutation,reason in (
            (lambda d:d.pop(ids[3]),'MISSING'),
            (lambda d:d.update({'cmpl-real-0-ffffffff':[]}),'DUPLICATE'),
            (lambda d:d.update({'cmpl-other-0-ffffffff':[]}),'SOURCE_SHAPE'),
            (lambda d:d.update({'cmpl-real-8-ffffffff':[]}),'SOURCE_SHAPE')):
            bad=copy.deepcopy(e);mutation(bad['ranks'][0]['value']['requests'])
            with self.assertRaisesRegex(ValueError,reason):resolve_ids(bad,'cmpl-real',[0,1])
    def test_cross_rank_and_missing_rank_are_rejected(self):
        ids,e=self.fixture();e['ranks'][1]['value']['requests'].pop(ids[0]);e['ranks'][1]['value']['requests']['cmpl-real-0-ffffffff']=[]
        with self.assertRaisesRegex(ValueError,'CROSS_RANK'):resolve_ids(e,'cmpl-real',[0,1])
        e['ranks'].pop()
        with self.assertRaisesRegex(ValueError,'RANK_SET'):resolve_ids(e,'cmpl-real',[0,1])

if __name__=='__main__':unittest.main()
