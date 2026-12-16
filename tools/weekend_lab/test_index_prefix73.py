"""Synthetic prefill witnesses, with no model or private input."""
import unittest

from index_prefix73 import group
from index_review52 import digest


class Membership(unittest.TestCase):
    def setUp(self):
        from index_review52 import OPERANDS
        self.prompts = [[1, 2, 3, 4],[1, 5, 6, 9]]
        keys = sorted(map(digest, self.prompts))
        self.rows = [
            dict(rank=0, phase='on', deployment='0'*64, topology='1'*64,
                 software='2'*64, variant='v', layer=1, case=4, forward=1, worker_step=4,
                 prefix=digest(self.prompts[c]), slot=s, choice=c, members=keys, batch=2,
                 position=3, span_end=4, span_start=0, ratio=2, topk=2, length=2,
                 raw=[0,1], prepared=[0,1], mla=[0,1], end_cmp=2, residual=0,
                 cmp_table=[2], page_size=128, page_count=4, selected_slots=[[2,0],[2,1]],
                 qli_consumed=True, mla_consumed=True, **dict.fromkeys(OPERANDS,'3'*64))
            for s,c in enumerate([1,0])]

    def test_preserves_slot_order(self):
        self.assertEqual(group(self.rows[::-1],self.rows[0],self.prompts),[1,0])

    def test_rejects_missing_and_foreign_members(self):
        for attr,value in [('worker_step',5),('rank',1),('slot',0),('choice',1),
                           ('span_start',1),('mla_consumed',False),('prefix','0'*64)]:
            with self.subTest(attr=attr):
                rows=[self.rows[0],dict(self.rows[1],**{attr:value})]
                with self.assertRaises(ValueError):
                    group(rows,rows[0],self.prompts)
