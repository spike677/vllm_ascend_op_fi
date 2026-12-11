import unittest
from p3_full_profile_control_window import compare_catalogues

class Tests(unittest.TestCase):
    def test_four_noncontiguous_workers_and_single_rank_disagreement(self):
        members=(2,4,6,8)
        rows=[dict(rank=r,value=dict(recipes={'r':dict(supported=True,targets=['x'])},
              shared_contracts=dict(public_names={'p':dict(allowed=True)}))) for r in members]
        before={'ranks':rows};after={'ranks':rows}
        self.assertEqual(compare_catalogues(before,after,{'r':dict(public_name='p')},members=members)['automatically_opened_names'],['p'])
        rows[-1]['value']['shared_contracts']['public_names']['p']['allowed']=False
        with self.assertRaisesRegex(AssertionError,'DISAGREES'):compare_catalogues(before,after,{'r':dict(public_name='p')},members=members)
        with self.assertRaises(AssertionError):compare_catalogues(before,{'ranks':rows[:-1]},{'r':dict(public_name='p')},members=members)

    def test_group_count_check_receives_all_actual_workers(self):
        from daily_group_cases import check_counts
        members=(2,4,6,8)
        rows=[dict(rank=r,ok=True,value=dict(failure=None,targets=[dict(applied=2,consumed=2,failed=0)])) for r in members]
        check_counts('logits','logits.random',dict(ranks=rows),[],members=members)
        for bad in (rows[:-1],rows[:-1]+[rows[0]]):
            with self.assertRaisesRegex(AssertionError,'RANKS'):
                check_counts('logits','logits.random',dict(ranks=bad),[],members=members)

if __name__=='__main__':unittest.main()
