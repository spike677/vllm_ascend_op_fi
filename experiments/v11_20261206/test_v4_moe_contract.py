import unittest
from fault_injection.b3.v4_moe_contract import prepared_rows


def example(route='MC2', rank=7, n=7):
    return dict(route=route, boundary='POST_PREPARE', tp_rank=rank, tp_size=8,
                input_rows=n, output_rows=1, replace_allreduce=False,
                padded_num_tokens=8, mc2_mask=[rank < n] if route != 'ALLTOALL' else None,
                request_row_ids=['r:token'+str(rank)] if rank < n else [None],
                request_row_join_proven=True)


class PreparedRowsTests(unittest.TestCase):
    def test_seven_eight_tokens_three_paths(self):
        for route in ('MC2','FUSED_MC2','ALLTOALL'):
            for n in (7,8):
                result=[prepared_rows(example(route,rank,n)) for rank in range(8)]
                self.assertEqual(sum(len(x['eligible_rows']) for x in result),n)
                self.assertEqual(sum(len(x['padding_rows']) for x in result),8-n)
                self.assertFalse(any(x['injection_enabled'] for x in result))
                if route=='FUSED_MC2':self.assertEqual(result[0]['public8_internal_boundary'],'UNAVAILABLE')

    def test_module_boundary_and_unknown_route_rejected(self):
        for changes in ({'route':None},{'boundary':'MLP_MODULE'},{'mc2_mask':None},
                        {'mc2_mask':[True]}, {'request_row_join_proven':False}):
            with self.assertRaises(ValueError):prepared_rows(dict(example(),**changes))

    def test_alltoall_uneven_split_is_not_ceil_padding(self):
        r=example('ALLTOALL',0,9);r.update(output_rows=2,request_row_ids=['r:0','r:1'])
        self.assertEqual(prepared_rows(r)['eligible_rows'],[0,1])
        r=example('ALLTOALL',7,9);r['request_row_ids']=['r:8']
        self.assertEqual(prepared_rows(r)['eligible_rows'],[0])
        r['mc2_mask']=[True]
        with self.assertRaisesRegex(ValueError,'ALLTOALL_HAS_NO'):prepared_rows(r)

    def test_already_sharded_paths_need_their_own_proof(self):
        r=example('MC2',7,1);r.update(replace_allreduce=True,mc2_mask=[False],request_row_ids=[None])
        self.assertEqual(prepared_rows(r)['padding_rows'],[0])
        r.update(route='ALLTOALL',mc2_mask=None)
        with self.assertRaisesRegex(ValueError,'SP_ROW_JOIN'):prepared_rows(r)
        r['upstream_sp_row_join_proven']=True
        self.assertEqual(prepared_rows(r)['padding_rows'],[0])


if __name__=='__main__':unittest.main()
