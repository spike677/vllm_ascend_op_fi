import copy,unittest
from shared_window_test import projection


class SharedReviewTests(unittest.TestCase):
    def test_request_join_ignores_batch_order_but_not_full_tensor_drift(self):
        before=dict(logits=[dict(logical_request=q,position=0,prefix_sha256='p'+q,sha256='l'+q) for q in ('a','b')],
            hidden_calls=[dict(request_tensors=[dict(logical_request=q,generation_position=0,tensors=[dict(sha256='h'+q)]) for q in ('a','b')])])
        after=copy.deepcopy(before);after['logits'].reverse();after['hidden_calls'][0]['request_tensors'].reverse()
        for r in after['logits']:r['statistics']=dict(fault_sha256=r.pop('sha256'))
        self.assertEqual(projection(before,True),projection(after,True))
        after['hidden_calls'][0]['request_tensors'][0]['tensors'][0]['sha256']='drift'
        self.assertNotEqual(projection(before,True),projection(after,True))

    def test_missing_duplicate_and_observation_errors_refuse(self):
        row=dict(logical_request='a',position=0,prefix_sha256='p',sha256='l')
        for data,reason in ((dict(logits=[row,row]),'DUPLICATE'),
            (dict(logits=[row],hidden_calls=[]),'JOIN_MISMATCH'),
            (dict(observation_errors=['missing']),'ASSOCIATION')):
            with self.assertRaisesRegex(ValueError,reason):projection(data,True)


if __name__=='__main__':unittest.main()
