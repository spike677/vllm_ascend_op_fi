import copy,unittest
from review_p3_live import review_state_reset

class Tests(unittest.TestCase):
    def receipt(self,members):
        return dict(state_recovery=dict(mode='STATE_RESET',prefix_cache_reset=True,workers=[
            dict(rank=r,ok=True,value=dict(request_state_resolved=True,evidence=dict(
                all_views_zero_verified=True,old_snapshot_written=False,layers=['actual'],sources={'source':'sha'}))) for r in members]))
    def test_actual_all_workers(self):
        for members in ((0,1),(2,4,6,8)):
            review_state_reset(self.receipt(members),members)
    def test_missing_duplicate_rank_and_unproven_reset(self):
        members=(2,4,6,8)
        for change in ('missing','duplicate','prefix','rpc','zero','old','layers','sources'):
            reply=self.receipt(members);receipt=reply['state_recovery'];row=receipt['workers'][0];ev=row['value']['evidence']
            if change=='missing':receipt['workers'].pop()
            elif change=='duplicate':receipt['workers'][-1]=copy.deepcopy(row)
            elif change=='prefix':receipt['prefix_cache_reset']=False
            elif change=='rpc':row['ok']=False
            elif change=='zero':ev['all_views_zero_verified']=False
            elif change=='old':ev['old_snapshot_written']=True
            else:ev[change]=[]
            with self.subTest(change=change),self.assertRaises(AssertionError):review_state_reset(reply,members)
if __name__=='__main__':unittest.main()
