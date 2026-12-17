from dataclasses import replace
from unittest import TestCase

import torch

from fault_injection.b3.service_restore_index import (
    GatherLayout, PaddingRead, substitute_index, verify_readback,
)


class RestoreTests(TestCase):
    def setUp(self):
        # Non-contiguous global ranks in group order. Logical 0 has a replica
        # in the second segment. Output padding points at row 0 by design.
        self.members=(6,2)
        self.frame=GatherLayout('a',4,self.members,4,(2,3),(0,2,None,None,0,1,3,None),4)
        self.index=torch.tensor([0,5,1,6,0])
        self.x=torch.arange(16,dtype=torch.bfloat16).view(8,2)
        self.x[0].zero_()
        self.x[4].zero_()
        self.w=PaddingRead('a',4,6,2,self.x,self.x[2].clone())

    def pick(self,**kw):
        opts=dict(indices=self.index,gathered=self.x,frame=self.frame,witness=self.w,target=1,
                  members=self.members,generation='a',step=4)
        return substitute_index(**{**opts,**kw})

    def review(self,index,result):
        return verify_readback(self.x,self.index,index,result,target=1,source=2,scheduled=4)

    def test_initialized_nonzero_with_replica(self):
        frozen=self.x.clone()
        index=self.pick()
        restored=self.x[index]
        restored[4:].zero_()
        self.assertTrue(self.review(index,restored)['value_changed'])
        self.assertEqual(index.tolist(),[0,2,1,6,0])
        self.assertEqual(self.index.tolist(),[0,5,1,6,0])
        self.assertTrue(torch.equal(frozen,self.x))

    def test_zero_and_non_writer_are_not_padding(self):
        for rank in self.members:
            with self.assertRaisesRegex(ValueError,'LIVE_SOURCE'):
                self.pick(witness=replace(self.w,rank=rank,local=0))

    def test_new_step_or_storage_needs_new_evidence(self):
        for w in (None,replace(self.w,step=3),replace(self.w,generation='b'),
                  replace(self.w,gathered=self.x.clone()),replace(self.w,rank=1)):
            with self.assertRaisesRegex(ValueError,'WITNESS'):
                self.pick(witness=w)

    def test_dirty_or_unwitnessed_source(self):
        with self.assertRaisesRegex(ValueError,'SOURCE_DRIFT'):
            self.pick(witness=replace(self.w,written=self.x[2]))
        self.x[2,0]+=1
        with self.assertRaisesRegex(ValueError,'SOURCE_DRIFT'):
            self.pick()

    def test_bad_partition(self):
        for members in ((2,6),(6,),(6,6)):
            with self.assertRaisesRegex(ValueError,'GROUP'):
                self.pick(members=members)
        with self.assertRaisesRegex(ValueError,'PADDING_CLASS'):
            self.pick(frame=replace(self.frame,local_lengths=(3,3)))
        with self.assertRaisesRegex(ValueError,'TARGET'):
            self.pick(target=4)
        with self.assertRaisesRegex(ValueError,'MAPPING'):
            self.pick(indices=torch.tensor([0,1,5,6,0]))

    def test_same_bytes_not_counted_as_effect(self):
        self.x[2].copy_(self.x[5])
        index=self.pick(witness=replace(self.w,written=self.x[2].clone()))
        self.assertFalse(self.review(index,self.x[index])['value_changed'])

    def test_extra_mutation_detected(self):
        index=self.pick()
        result=self.x[index]
        result[0,0]=-0.
        with self.assertRaisesRegex(ValueError,'OTHER_ROW'):
            self.review(index,result)
        index[4]=7
        with self.assertRaisesRegex(ValueError,'OTHER_INDEX'):
            self.review(index,result)

    def test_four_groups_eight_workers(self):
        for rank in range(4):
            members=(rank,rank+4)
            index=self.pick(members=members,frame=replace(self.frame,members=members),
                            witness=replace(self.w,rank=members[1],local=3,written=self.x[7].clone()))
            self.assertEqual(index[1].item(),7)

    def test_empty_rank_still_requires_initialized_source(self):
        frame=replace(self.frame,local_lengths=(0,4),logical=(None,)*4+(0,1,2,3))
        idx=torch.arange(4,8)
        with self.assertRaisesRegex(ValueError,'WITNESS'):
            self.pick(frame=frame,indices=idx,witness=None)
        self.assertEqual(self.pick(frame=frame,indices=idx).tolist(),[4,2,6,7])
