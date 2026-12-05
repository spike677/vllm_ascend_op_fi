import copy
import unittest
from batch_review import choices_by_index,joined_frames


class BatchReviewTests(unittest.TestCase):
    def fixture(self):
        ids=['cmpl-batch-'+str(i) for i in range(8)]
        docs={rank:dict(complete=True,dropped=0,frames=[dict(rank=rank,sequence=4,
            scheduled={i:1 for i in ids},owner='same',generation=1,recipe_sha256='a'*64,
            failure=None,target_count_delta=[[1,1,0]])]) for rank in (0,1)}
        return ids,docs

    def test_choice_order_is_not_request_order_and_nonfinite_has_no_text(self):
        actual=choices_by_index(dict(choices=[dict(index=i,text=str(i)) for i in reversed(range(8))]))
        self.assertEqual(actual[2]['text'],'2')
        self.assertIsNone(choices_by_index(dict(status='NONFINITE_RESULT',choices=[])))
        with self.assertRaisesRegex(ValueError,'INDEX_SET'):
            choices_by_index(dict(choices=[dict(index=0)]*8))

    def test_actual_frames_require_both_ranks_not_just_eight_sent_requests(self):
        ids,docs=self.fixture();self.assertEqual(joined_frames(docs,ids,(0,1))['max_actual_batch'],8)
        for mutate,code in (
            (lambda d:d.pop(1),'RANK_SET'),
            (lambda d:d[1].update(dropped=1),'TRUNCATED'),
            (lambda d:d[1]['frames'][0].update(owner='foreign'),'CROSS_RANK'),
            (lambda d:d[0]['frames'][0].update(target_count_delta=[[1,0,0]]),'CONSUMER'),
            (lambda d:d[0]['frames'].append(d[0]['frames'][0]),'DUPLICATE')):
            bad=copy.deepcopy(docs);mutate(bad)
            with self.assertRaisesRegex(ValueError,code):joined_frames(bad,ids,(0,1))

    def test_serial_b1_cannot_pass_b8_even_when_all_requests_return(self):
        ids,docs=self.fixture()
        for rank,doc in docs.items():
            base=doc['frames'][0]
            doc['frames']=[dict(base,sequence=i,scheduled={rid:1},target_count_delta=[[0,0,0]]) for i,rid in enumerate(ids)]
        with self.assertRaisesRegex(ValueError,'NOT_ALL_REQUESTS'):
            joined_frames(docs,ids,(0,1))
