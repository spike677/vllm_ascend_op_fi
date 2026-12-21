from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
from pathlib import Path
import tempfile
from threading import Barrier, BrokenBarrierError
from types import SimpleNamespace as Box
import unittest

import numpy as np

from dcatpfi_tools.service_ep_frames import FrameLog, PAGE_BUDGET, RUNNER, available, frame_for, ordered
from fault_injection.b3.service_expert_join import Stream, roster, shared_read, valid_rows


def item(count=2,dummy=False):
    return dict(runner=RUNNER,total=count,counts=[count],dummy=dummy,profile=False,
                slots=[] if dummy else [9],requests=['a'*64])


def runner_call():
    import torch
    runner=Box(req_states=Box(req_id_to_index={'a':9,'b':2}),
               vllm_config=Box(parallel_config=Box(tensor_parallel_size=2)))
    batch=Box(req_ids=['b','a'],num_reqs=2,idx_mapping_np=np.array([2,9]),
              num_scheduled_tokens=np.array([1,2]),query_start_loc_np=np.array([0,1,3]),
              num_tokens=3,num_draft_tokens=0,num_tokens_after_padding=4,
              is_padding=torch.tensor([False,False,False,True]))
    sched=Box(num_scheduled_tokens={'a':2,'b':1},total_num_scheduled_tokens=3)
    local=dict(self=runner,input_batch=batch,scheduler_output=sched,dummy_run=False,is_profile=False)
    return Box(f_code=Box(co_name='execute_model'),f_globals={'__name__':RUNNER},f_locals=local),runner,batch


def publish_and_gather(log,step,frame,gather,release_reader=None):
    log.publish(step,frame)
    if release_reader is not None:
        release_reader.wait()
    gather.wait()


class Sources(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)
        self.left=self.open(12)
        self.right=self.open(4)

    def open(self,rank):
        log=FrameLog(self.path,'0'*64,[12,4],rank,3,capacity=32)
        self.addCleanup(log.close)
        return log

    def test_source_order_follows_batch(self):
        runner=Box(req_states=Box(req_id_to_index={'a':9,'b':2}))
        batch=Box(req_ids=['b','a'],num_reqs=2,idx_mapping_np=np.array([2,9]),
                  num_scheduled_tokens=np.array([1,4]),query_start_loc_np=np.array([0,1,5]),
                  num_tokens=5,num_draft_tokens=0)
        sched=Box(num_scheduled_tokens={'a':4,'b':1},total_num_scheduled_tokens=5)
        s=ordered(runner,batch,sched,capacity=32)
        self.assertEqual((s['counts'],s['slots']),([1,4],[2,9]))
        self.assertEqual(s['requests'][0],hashlib.sha256(b'b').hexdigest())
        sched.num_scheduled_tokens={'a':1,'b':4}
        with self.assertRaisesRegex(ValueError,'EP_SOURCE_ORDER'):
            ordered(runner,batch,sched,capacity=32)
        batch.idx_mapping_np=np.array([9,2])
        with self.assertRaises(ValueError):
            ordered(runner,batch,sched,capacity=32)

    def test_same_step_axis_and_slot_drift(self):
        from unittest.mock import patch
        from dcatpfi_tools import service_ep_frames as frames
        runner=Box(req_states=Box(req_id_to_index={'a':9,'b':2}))
        batch=Box(req_ids=['b','a'],num_reqs=2,idx_mapping_np=np.array([2,9]),
                  num_scheduled_tokens=np.array([1,4]),query_start_loc_np=np.array([0,1,5]),
                  num_tokens=5,num_draft_tokens=0)
        sched=Box(num_scheduled_tokens={'a':4,'b':1},total_num_scheduled_tokens=5)
        with patch.object(frames,'request_rows',wraps=frames.request_rows) as calls:
            token=frames.STEP_AXIS.set({})
            try:
                axes=[]
                for _ in range(40):
                    ordered(runner,batch,sched,capacity=32,axis=axes)
                self.assertEqual((calls.call_count,len(axes)),(1,40))
                batch.idx_mapping_np[0]=3
                with self.assertRaisesRegex(ValueError,'EP_INPUT_BATCH'):
                    ordered(runner,batch,sched,capacity=32)
                runner.req_states.req_id_to_index['b']=3
                self.assertEqual(ordered(runner,batch,sched,capacity=32)['slots'],[3,9])
                batch.query_start_loc_np[1]=2
                with self.assertRaisesRegex(ValueError,'EP_INPUT_BATCH'):
                    ordered(runner,batch,sched,capacity=32)
            finally:
                frames.STEP_AXIS.reset(token)
            batch.query_start_loc_np[1]=1
            ordered(runner,batch,sched,capacity=32)
            self.assertEqual(calls.call_count,5)

    def test_full_column_schedule_and_high_slot(self):
        ids=[f'request-{i}' for i in range(32)]
        slots=list(reversed(range(32)))
        runner=Box(req_states=Box(req_id_to_index=dict(zip(ids,slots))))
        batch=Box(req_ids=ids,num_reqs=32,idx_mapping_np=np.array(slots),
                  num_scheduled_tokens=np.ones(32,dtype=int),query_start_loc_np=np.arange(33),
                  num_tokens=32,num_draft_tokens=0)
        sched=Box(num_scheduled_tokens=dict.fromkeys(ids,1),total_num_scheduled_tokens=32)
        frame=ordered(runner,batch,sched,capacity=32)
        self.assertEqual(frame['slots'],slots)
        with self.assertRaisesRegex(ValueError,'SOURCE_SLOTS'):
            ordered(runner,batch,sched,capacity=8)
        frame.update(total=32,runner=RUNNER,dummy=False,profile=False)
        dummy=item(1,True)
        self.left.publish(1,frame)
        self.right.publish(1,dummy)
        receipt=self.left.consume(1,frame,32)
        self.assertEqual(receipt,self.right.consume(1,dummy,32))
        self.assertEqual(receipt[1],[(0,i) for i in range(32)]+[None]*32)
        self.assertEqual(len(receipt[2]),32)
        for bad in (32,True,-1,30):
            with self.assertRaisesRegex(ValueError,'SOURCE_SLOTS'):
                available([dict(frame,slots=[bad]+slots[1:]),dummy],[12,4],32,capacity=32)

    def test_runner_padding_preserves_source_prefix_through_column(self):
        call,runner,batch=runner_call()
        a=frame_for(call,runner,capacity=32)
        b=item(1,True)
        self.assertEqual((a['total'],valid_rows(a),valid_rows(b)),(4,3,0))
        self.left.publish(1,a)
        self.right.publish(1,b)
        proof=self.left.consume(1,a,4)
        self.assertEqual(proof,self.right.consume(1,b,4))
        self.assertEqual(proof[1],[(0,0),(0,1),(0,2)]+[None]*5)
        self.assertEqual([(x.start,x.stop) for x in proof[2]],[(0,1),(1,3)])
        for extent in (3,5):
            with self.assertRaisesRegex(ValueError,'EP_SOURCE_WIDTH'):
                available([a,b],[12,4],extent,capacity=32)
            with self.assertRaisesRegex(ValueError,'EP_SOURCE_WIDTH'):
                roster([dict(frame=f,returned=f['total']) for f in (a,b)],[12,4],extent)
        for change in ({'mask':'unknown'},{'physical':3},{'padding':0},{'valid':2},{'tp_width':1}):
            bad=dict(a,runner_extent=dict(a['runner_extent'],**change))
            with self.assertRaisesRegex(ValueError,'EP_RUNNER_PADDING'):
                available([bad,b],[12,4],4,capacity=32)
        with self.assertRaisesRegex(ValueError,'EP_RUNNER_PADDING'):
            frame_for(call,runner,capacity=32,tp_width=1)
        batch.is_padding[2]=True
        with self.assertRaisesRegex(ValueError,'Q4_PHYSICAL_ROWS'):
            frame_for(call,runner,capacity=32)
        del a['runner_extent']
        with self.assertRaisesRegex(ValueError,'EP_SCHEDULE'):
            valid_rows(a)

    def test_padded_stream_counts_business_only_and_proves_first_consumer(self):
        call,runner,_=runner_call()
        a=frame_for(call,runner,capacity=32)
        frames=[a,item(1,True)]
        source=[[key,0,i,'score'] for key,n in zip(a['requests'],a['counts'],strict=True)
                for i in range(n)]+[None]
        edge=dict(rank=12,column=[12,4],operation='op',local=[0],source=source,runner_extent=a['runner_extent'],
                  score_rows=['score']*8,final='out',local_reader='out',valid_by_engine=[3,0])
        row=dict(frame=a,returned=4,step=1,extent=4,part='a',parts=['a','b'],edges=edge,
                 calls=['w13','w2','combine','reduce_scatter'],bad_scores=[3,5],
                 bad_prob=[],bad_input=[],bad_output=[3])
        placement=Box(members=(12,4),slots=((0,),(1,)),identity='p')
        plan=Box(logical=((0,),)*8,local_start=0,local_end=1,mapping=(0,1),
                 local_order=tuple((i,0) for i in range(8)))
        def run(event):
            ledger=Stream(12,placement.members,placement,False,generation='op')
            ledger.complete(event,frames,plan,1)
            return ledger.snapshot()
        receipt=run(row)
        self.assertEqual((receipt['tokens'],receipt['local_tokens'],receipt['physical_rows'],
                          receipt['active_pairs'],receipt['excluded']),(3,3,8,3,5))
        for bad in ([2],[4]):
            with self.assertRaisesRegex(ValueError,'EP_STREAM_BUSINESS_bad_output'):
                run(dict(row,bad_output=bad))
        for bad in (source[:-1],source[:2]+[None,source[2]],source[:3]+[source[0]]):
            with self.assertRaisesRegex(ValueError,'EP_STREAM_RETURN'):
                run(dict(row,edges=dict(edge,source=bad)))
        with self.assertRaisesRegex(ValueError,'EP_STREAM_RETURN'):
            run(dict(row,edges=dict(edge,runner_extent=None)))
        domain=dict(engine=0,members=2,tokens=3,scale_bits=1,local=3,codes=1,scales=1,changed=1)
        reads=[dict(domains=[domain],codes=1,scales=1,changed=1),{}]
        shared_read([dict(frame=a,reads=reads)])
        domain['tokens']=4
        with self.assertRaisesRegex(ValueError,'EP_SHARED_BATCH'):
            shared_read([dict(frame=a,reads=reads)])

    def test_capacity_is_part_of_peer_receipt(self):
        a,b=item(),item(1,True)
        self.left.publish(1,a)
        self.right.close()
        alt=FrameLog(self.path,'0'*64,[12,4],4,3,capacity=8)
        self.addCleanup(alt.close)
        alt.publish(1,b)
        with self.assertRaisesRegex(ValueError,'EP_SOURCE_CAPACITY_DRIFT'):
            self.left.consume(1,a,2)
        self.assertEqual(self.left.seen,0)
        for n in (0,True,1.0,-1):
            with self.assertRaisesRegex(ValueError,'EP_SOURCE_CAPACITY'):
                FrameLog(self.path,'a'*64,[12,4],4,3,capacity=n)

    def test_double_buffer_handles_sparse_and_full_batches_beyond_sampling_window(self):
        def batch(n):
            return dict(item(n),requests=[f'{i:064x}' for i in range(n)],
                        counts=[1]*n,slots=list(range(255,255-n,-1)))

        # Only two frames are resident, including when the publishing worker
        # executes remote experts on behalf of a fully occupied peer.
        left,right=[FrameLog(self.path,'a'*64,[12,4],rank,capacity=256) for rank in (12,4)]
        for log in (left,right):
            self.addCleanup(log.close)
            self.assertLessEqual(2*log.slot,PAGE_BUDGET)
        dummy=item(1,True)
        full,sparse=batch(256),batch(1)
        effective=0
        for step in range(1,261):
            active=full if step%4==1 else sparse
            a,b=(active,dummy) if step%2 else (dummy,active)
            left.publish(step,a)
            right.publish(step,b)
            width=active['total']
            pair=left.consume(step,a,width)
            self.assertEqual(pair,right.consume(step,b,width))
            self.assertEqual(pair[0],[a,b])
            self.assertEqual([o for o in pair[1] if o is not None],
                             [(int(a['dummy']),i) for i in range(width)])
            self.assertEqual(len(pair[2]),width)
            effective+=width
        self.assertGreater(effective,4096)
        for log in (left,right):
            self.assertEqual((log.sent,log.seen,log.acknowledged),(260,260,259))
            data=log.paths[log.rank].read_bytes()
            self.assertEqual(len(data),2*log.slot)
            self.assertNotIn(full['requests'][-1].encode(),data)

    def test_concurrent_columns_alternate_fast_writer_over_360_steps(self):
        # The first barrier stands in for native gather completion. The test
        # alone uses the second to force a publication one step ahead of a read.
        gather=Barrier(2,timeout=5)
        ahead=Barrier(2,timeout=5)
        steps=360

        def leader(step):
            return (step//2)%2

        def worker(side,log):
            digest=hashlib.sha256()
            own=0
            for step in range(1,steps+1):
                source=step%2
                n=(1,37,38)[step%3]
                frame=item(1,True)
                if side==source:
                    frame=dict(item(n),counts=[1]*n,slots=list(range(37,37-n,-1)),
                               requests=[f'{step*100+i:064x}' for i in range(n)])
                    own+=n
                led_last=step>1 and side==leader(step-1)
                publish_and_gather(log,step,frame,gather,ahead if led_last else None)
                if step<steps and side!=leader(step):
                    ahead.wait()  # Peer must publish step+1 before our read.
                frames,origins,spans=log.consume(step,frame,n)
                self.assertTrue(frames[1-source]['dummy'])
                self.assertEqual([o for o in origins if o is not None],[(source,i) for i in range(n)])
                self.assertEqual(len(spans),n)
                digest.update(bytes.fromhex(log.receipt))
            self.assertEqual(log.seen,steps)
            self.assertGreater(own,4096)
            return digest.digest()

        with ExitStack() as cleanup:
            logs=[]
            for rank in (12,4):
                log=FrameLog(self.path,'e'*64,[12,4],rank,capacity=38)
                cleanup.callback(log.close)
                logs.append(log)
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks=[pool.submit(worker,i,log) for i,log in enumerate(logs)]
                try:
                    self.assertEqual(tasks[0].result(timeout=30),tasks[1].result(timeout=30))
                finally:
                    gather.abort()
                    ahead.abort()
        self.assertTrue(all(not path.exists() for path in logs[0].paths.values()))

    def test_actual_frame_budget_not_declared_capacity(self):
        log=FrameLog(self.path,'a'*64,[12,4],12,capacity=8192)
        self.addCleanup(log.close)
        self.assertEqual(2*log.slot,PAGE_BUDGET)
        huge=dict(item(8192),counts=[1]*8192,slots=list(range(8192)),
                  requests=[f'{i:064x}' for i in range(8192)])
        with self.assertRaisesRegex(ValueError,'EP_LOG_SIZE'):
            log.publish(1,huge)
        self.assertEqual(log.sent,0)
        self.assertFalse(any(log.paths[12].read_bytes()))

    def test_fast_publisher_preserves_slow_peer_and_checks_ack(self):
        a,b=item(),item(1,True)
        self.left.publish(1,a)
        self.right.publish(1,b)
        first=self.left.consume(1,a,2)
        self.left.publish(2,b)
        with self.assertRaisesRegex(ValueError,'EP_LOG_SEQUENCE'):
            self.left.publish(3,a)
        self.assertEqual(first,self.right.consume(1,b,2))
        # Different prior pair, despite a valid epoch and step number.
        self.right.receipt='c'*64
        self.right.publish(2,a)
        for log,frame in ((self.left,b),(self.right,a)):
            with self.assertRaisesRegex(ValueError,'EP_LOG_ACK'):
                log.consume(2,frame,2)
            self.assertEqual(log.acknowledged,0)
            with self.assertRaisesRegex(ValueError,'EP_LOG_SEQUENCE'):
                log.publish(3,a)

    def test_old_generation_and_prior_turn_in_same_slot_rejected(self):
        a,b=item(),item(1,True)
        self.left.publish(1,a)
        self.right.publish(1,b)
        path=self.right.paths[4]
        first=path.read_bytes()
        other=FrameLog(self.path,'a'*64,[12,4],4,capacity=32)
        self.addCleanup(other.close)
        other.publish(1,b)
        path.write_bytes(other.paths[4].read_bytes())
        with self.assertRaisesRegex(ValueError,'EP_LOG_STALE'):
            self.left.consume(1,a,2)
        path.write_bytes(first)
        for step in (1,2):
            self.left.consume(step,a,2)
            self.right.consume(step,b,2)
            self.left.publish(step+1,a)
            self.right.publish(step+1,b)
        path.write_bytes(first)
        with self.assertRaisesRegex(ValueError,'EP_LOG_STALE'):
            self.left.consume(3,a,2)
        self.assertEqual(self.left.seen,2)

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
        _,origins=available([a,b],[12,4],3,capacity=32)
        self.assertEqual([(s.start,s.stop) for s in origins],[(0,1),(3,6)])
        self.assertNotEqual(origins[0].sequence,origins[1].sequence)
        for invalid in (dict(a,slots=[]),dict(a,profile=True),dict(a,total=3),dict(a,counts=[True])):
            with self.assertRaises(ValueError):
                available([invalid,b],[12,4],3,capacity=32)

    def test_missing_partner_no_wait_and_no_retry(self):
        # A timeout at the simulated gather cannot authorize reuse or
        # advance a receipt. FrameLog itself must never wait for its peer.
        with self.assertRaises(BrokenBarrierError):
            publish_and_gather(self.left,1,item(),Barrier(2,timeout=0.01))
        with self.assertRaisesRegex(ValueError,'EP_LOG_DIGEST'):
            self.left.consume(1,item(),2)
        self.assertEqual((self.left.sent,self.left.seen,self.left.receipt),(1,0,None))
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
