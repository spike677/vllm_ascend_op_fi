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

if __name__=='__main__':unittest.main()
