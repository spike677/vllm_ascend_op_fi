import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace as Box
import unittest

import numpy as np

from dcatpfi_tools.service_ep_frames import FrameLog, RUNNER, available, ordered


def item(count=2,dummy=False):
    return dict(runner=RUNNER,total=count,counts=[count],dummy=dummy,profile=False,
                slots=[] if dummy else [9],requests=['a'*64])


class Sources(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)
        self.left=self.open(12)
        self.right=self.open(4)

    def open(self,rank):
        log=FrameLog(self.path,'0'*64,[12,4],rank,3)
        self.addCleanup(log.close)
        return log

    def test_source_order_follows_batch(self):
        runner=Box(req_states=Box(req_id_to_index={'a':9,'b':2}))
        batch=Box(req_ids=['b','a'],num_reqs=2,idx_mapping_np=np.array([2,9]),
                  num_scheduled_tokens=np.array([1,4]),query_start_loc_np=np.array([0,1,5]),
                  num_tokens=5,num_draft_tokens=0)
        sched=Box(num_scheduled_tokens={'a':4,'b':1},total_num_scheduled_tokens=5)
        s=ordered(runner,batch,sched)
        self.assertEqual((s['counts'],s['slots']),([1,4],[2,9]))
        self.assertEqual(s['requests'][0],hashlib.sha256(b'b').hexdigest())
        sched.num_scheduled_tokens={'a':1,'b':4}
        with self.assertRaisesRegex(ValueError,'EP_SOURCE_ORDER'):
            ordered(runner,batch,sched)
        batch.idx_mapping_np=np.array([9,2])
        with self.assertRaises(ValueError):
            ordered(runner,batch,sched)

    def test_empty_origin_has_remote_experts_and_no_local_rows(self):
        a,b=item(1,True),item(2)
        self.left.publish(1,a)
        self.right.publish(1,b)
        proof=self.left.consume(1,a,2)
        self.assertEqual(proof,self.right.consume(1,b,2))
        self.assertEqual(proof[1],[None,None,(1,0),(1,1)])
        self.assertEqual([(s.start,s.stop) for s in proof[2]],[(2,4)])
        for handle in (self.left,self.right):
            handle.publish(2,a)
        self.assertEqual(self.left.consume(2,a,1)[2],[])
        self.right.consume(2,a,1)
        for handle in (self.left,self.right):
            handle.close()
        self.assertEqual(list(self.path.iterdir()),[])

    def test_gaps_are_not_a_request(self):
        a,b=item(1),item(3)
        _,origins=available([a,b],[12,4],3)
        self.assertEqual([(s.start,s.stop) for s in origins],[(0,1),(3,6)])
        self.assertNotEqual(origins[0].sequence,origins[1].sequence)
        for invalid in (dict(a,slots=[]),dict(a,profile=True),dict(a,total=3),dict(a,counts=[True])):
            with self.assertRaises(ValueError):
                available([invalid,b],[12,4],3)

    def test_missing_partner_no_wait_and_no_retry(self):
        self.left.publish(1,item())
        with self.assertRaisesRegex(ValueError,'EP_LOG_DIGEST'):
            self.left.consume(1,item(),2)
        with self.assertRaises(ValueError):
            self.left.publish(2,item())
        with self.assertRaises(FileExistsError):
            self.open(12)

    def test_replayed_slot_wrong_rank_and_corruption(self):
        for pos in (0,1):
            a=item()
            handle=(self.left,self.right)[pos]
            handle.publish(1,a)
        p=self.right.paths[4]
        data=p.read_bytes()
        p.write_bytes(self.left.paths[12].read_bytes())
        with self.assertRaisesRegex(ValueError,'EP_LOG_STALE'):
            self.left.consume(1,a,2)
        p.write_bytes(bytes([data[0]^1])+data[1:])
        with self.assertRaisesRegex(ValueError,'EP_LOG_DIGEST'):
            self.left.consume(1,a,2)
        p.write_bytes(data)
        self.left.consume(1,a,2)
        with self.assertRaisesRegex(ValueError,'EP_GATHER_SEQUENCE'):
            self.left.consume(1,a,2)
