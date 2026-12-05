import unittest
import torch
from fault_injection.b3.frame_evidence import FrameEvidence


class FrameTests(unittest.TestCase):
    def test_real_order_device_deltas_and_truncation(self):
        frames=FrameEvidence(capacity=2);counts=torch.zeros((2,3),dtype=torch.int64)
        for sequence in range(3):
            record=frames.begin(rank=1,sequence=sequence,owner='o',generation=1,recipe_sha256='f'*64,
                scheduled={'r2':8,'r1':4},counts=counts,skipped=sequence)
            counts[0,0]+=1;counts[0,1]+=1
            frames.finish(record,counts,sequence+1,failure=None)
        page=frames.page(0,1)
        self.assertFalse(page['complete']);self.assertEqual(page['dropped'],1)
        self.assertEqual(page['frames'][0]['target_count_delta'],[[1,1,0],[0,0,0]])
        self.assertEqual(list(page['frames'][0]['scheduled']),['r2','r1'])
        self.assertEqual(frames.page(page['next_cursor'],1)['frames'][0]['sequence'],2)
        for cursor,limit in ((-1,1),(3,1),(True,1),(0,33)):
            with self.assertRaisesRegex(ValueError,'CURSOR'):frames.page(cursor,limit)

    def test_invalid_scheduler_does_not_create_a_frame(self):
        frames=FrameEvidence()
        for scheduled in ({},{'r':0},{'r':True},{'':1}):
            with self.assertRaisesRegex(ValueError,'SCHEDULER'):
                frames.begin(rank=0,sequence=1,owner='o',generation=1,recipe_sha256='a'*64,
                    scheduled=scheduled,counts=torch.zeros((1,3)),skipped=0)
        self.assertEqual(frames.rows,[])
