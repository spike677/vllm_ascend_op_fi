import copy,unittest
from rc1_environment_identity import group_rows


class EnvironmentIdentityTests(unittest.TestCase):
    def test_runtime_members_and_local_positions_are_required(self):
        good=dict(results=[dict(ok=True,rank=r,value=dict(members=[3,7],local_rank=i)) for i,r in enumerate((3,7))])
        self.assertEqual(len(group_rows(good,[3,7])),2)
        for change in ('missing','duplicate','order','local','negative','absent','outside'):
            bad=copy.deepcopy(good)
            if change=='missing':bad['results'].pop()
            elif change=='duplicate':bad['results'][1]['rank']=3
            elif change=='order':bad['results'][1]['value']['members']=[7,3]
            elif change=='local':bad['results'][1]['value']['local_rank']=0
            elif change=='negative':bad['results'][1]['value']['local_rank']=-1
            elif change=='absent':del bad['results'][1]['value']['local_rank']
            else:bad['results'][1]['value']['local_rank']=2
            with self.assertRaises(ValueError):group_rows(bad,[3,7])


if __name__=='__main__':unittest.main()
