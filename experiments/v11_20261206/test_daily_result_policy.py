import copy
import unittest
from tools.daily_result_policy import verification,targets


def partial():
    def output(h):
        return dict(output=dict(logits=[dict(rank=r,requests=[dict(index=[0],steps=[
            dict(request_row_join=True,logits_sha256=h)])]) for r in (0,1)]))
    return dict(status='HIT_OBSERVED_CONSUMPTION_PARTIAL',code='DAILY_READER_UNRECOGNIZED_OUTPUT_CHANGED',
                baseline=output('a'*64),fault=output('b'*64),
                warnings=[dict(rank=r,target='site',code='CONSUMPTION_UNPROVEN') for r in (0,1)])


class DailyResultPolicyTests(unittest.TestCase):
    def test_warning_retains_failed_unproven_counts(self):
        p=partial();query=dict(ranks=[dict(rank=r,ok=True,value=dict(failure=None,
            targets=[dict(name='site',applied=4,consumed=0,failed=4)])) for r in (0,1)])
        self.assertEqual(targets(query,p),[(0,'site'),(1,'site')])
        self.assertEqual(query['ranks'][0]['value']['targets'][0]['failed'],4)
        with self.assertRaisesRegex(ValueError,'CONSUMPTION_UNPROVEN'):
            targets(query,dict(status='HIT_AND_CONSUMER_PROVEN'))

    def test_no_change_or_missing_rank_has_explicit_code(self):
        p=partial();p['fault']=copy.deepcopy(p['baseline'])
        with self.assertRaisesRegex(ValueError,'NO_DOWNSTREAM_CHANGE'):verification(p)
        p=partial();p['fault']['output']['logits'].pop()
        with self.assertRaisesRegex(ValueError,'RANK_SET'):verification(p)
        with self.assertRaisesRegex(ValueError,'VERIFICATION_STATUS'):verification(dict(status='NO_HIT'))

    def test_undeclared_target_failure_is_not_covered_by_another_warning(self):
        query=dict(ranks=[dict(rank=r,ok=True,value=dict(failure=None,
            targets=[dict(name='other',applied=4,consumed=0,failed=4)])) for r in (0,1)])
        with self.assertRaisesRegex(ValueError,'CONSUMPTION_UNPROVEN:other'):targets(query,partial())

    def test_later_numerical_change_counts_but_length_alone_does_not(self):
        p=partial();p['fault']=copy.deepcopy(p['baseline'])
        for stage in ('baseline','fault'):
            for rank in p[stage]['output']['logits']:
                rank['requests'][0]['steps'].append(dict(request_row_join=True,
                    logits_sha256=('b' if stage=='fault' else 'a')*64))
        self.assertEqual(verification(p),{(0,'site'),(1,'site')})
        for rank in p['baseline']['output']['logits']:
            rank['requests'][0]['steps'].pop()
        with self.assertRaisesRegex(ValueError,'NO_DOWNSTREAM_CHANGE'):verification(p)


if __name__=='__main__':unittest.main()
