import unittest
from fault_injection.b3.group import Group, frame_policy


class GroupTests(unittest.TestCase):
    def test_four_rank_actual_members_and_tp2_regression(self):
        for members in ((8,9), (8,10,12,14)):
            replies=[dict(rank=r,members=members,sequence=9,owner='one') for r in members]
            for local in range(len(members)):
                group=Group(members,local)
                self.assertEqual(group.rank,members[local])
                self.assertEqual(group.checked_replies(list(reversed(replies)),sequence=9,owner='one'),replies)
                for kind in ('replicated','row_sharded','column_sharded'):
                    a=group.applicability(kind)
                    self.assertTrue(a['applicable']);self.assertFalse(a['qualified'])
                for kind in ('vocabulary','kv_head','communication','batch_shared'):
                    self.assertTrue(group.applicability(kind)['applicable'])
                    self.assertTrue(group.applicability(kind)['required_facts'])

    def test_missing_duplicate_or_different_owner_rank_refuses(self):
        group=Group((8,10,12,14),1)
        replies=[dict(rank=r,members=group.members,sequence=9,owner='one') for r in group.members]
        for invalid in [replies[:-1],replies[:-1]+[replies[0]]]:
            with self.assertRaisesRegex(ValueError,'RANK_REPLY'):
                group.checked_replies(invalid,sequence=9,owner='one')
        replies[-1]['owner']='two'
        with self.assertRaisesRegex(ValueError,'STATE_DIVERGED'):
            group.checked_replies(replies,sequence=9,owner='one')

    def test_batch_transient_and_request_owned_skip(self):
        requests=['a','b']
        self.assertTrue(frame_policy('replicated',requests,'daily')['apply'])
        self.assertEqual(frame_policy('row_sharded',requests,'daily')['accounting'],'frame')
        self.assertEqual(frame_policy('replicated',requests,'acceptance')['accounting'],'request')
        self.assertFalse(frame_policy('kv_head',requests,'daily')['apply'])
        self.assertTrue(frame_policy('kv_head',['a'],'daily')['apply'])


if __name__ == '__main__': unittest.main()
