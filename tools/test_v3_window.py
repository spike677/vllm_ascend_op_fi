import copy
import unittest
from tools.v3_window import compare_catalogues,verify_cycle


class ReviewTests(unittest.TestCase):
    def catalogue(self):
        return dict(ranks=[dict(rank=i,value=dict(recipes={'r':dict(supported=True,targets=['a','b'])},
             shared_contracts=dict(public_names={'p':dict(allowed=True)},name_states={'p':'available_unvalidated'}))) for i in (0,1)])

    def test_catalogue_target_order_and_state_differences_are_retained(self):
        before=self.catalogue();after=copy.deepcopy(before)
        after['ranks'][1]['value']['recipes']['r']['targets'].reverse()
        report=compare_catalogues(before,after,{'r':dict(public_name='p')})
        self.assertEqual(report['automatically_opened_count'],1)
        self.assertFalse(report['rows'][1]['targets_equal'])
        self.assertEqual(report['rows'][1]['differences']['targets']['new'],['b','a'])

    def test_catalogue_missing_rank_rejected(self):
        before=self.catalogue();after=self.catalogue();after['ranks'].pop()
        with self.assertRaises(AssertionError):compare_catalogues(before,after,{'r':dict(public_name='p')})

    def test_catalogue_disagreed_opening_rejected(self):
        before=self.catalogue();after=self.catalogue()
        after['ranks'][1]['value']['shared_contracts']['public_names']['p']['allowed']=False
        with self.assertRaisesRegex(AssertionError,'DISAGREES'):compare_catalogues(before,after,{'r':dict(public_name='p')})

    def cycle(self):
        stages=dict(baseline=['base']*16,fault=['fault']*16,restored=['base']*16)
        query=dict(ranks=[dict(rank=i,ok=True,value=dict(failure=None,targets=[dict(applied=3,consumed=3,failed=0)])) for i in (0,1)])
        audits=[dict(rank=i) for i in (0,1)]
        return stages,query,audits

    def test_recovery_checked_within_instance_without_c22_equality(self):verify_cycle(*self.cycle())

    def test_recovery_mismatch_never_passes(self):
        stages,query,audits=self.cycle();stages['restored'][0]='changed'
        with self.assertRaisesRegex(AssertionError,'RESTORATION'):verify_cycle(stages,query,audits)

    def test_per_target_zero_or_incomplete_consumer_rejected(self):
        for consumed in (0,2):
            stages,query,audits=self.cycle();query['ranks'][1]['value']['targets'][0]['consumed']=consumed
            with self.assertRaisesRegex(AssertionError,'CONSUMPTION'):verify_cycle(stages,query,audits)


if __name__=='__main__':unittest.main()
