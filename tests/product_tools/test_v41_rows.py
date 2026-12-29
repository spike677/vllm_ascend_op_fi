"""V1 decoder compaction must preserve request ownership and effective position."""
import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch

from fault_injection.b3.service_v41_rows import QueryRows
from fault_injection.b3.quant_squeeze import Span
from test_v41_production import Run


def fixture():
    # Two prefills and one decode. Middle prefill needs every prompt score.
    ids=('alpha','beta','gamma')
    lengths=(6,4,1)
    source=[0,6,10,11]
    kept=[0,3,7,8]
    frame=(dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=ids,
                token_row_ranges={key:source[i:i+2] for i,key in enumerate(ids)}),dict(zip(ids,lengths)))
    r=NS(input_batch=NS(req_ids=list(ids)),num_prompt_logprobs={'beta':1},
         _decoder_replay_context=object(),_decoder_replay_num_tokens=8,
         _decoder_replay_num_actual_tokens=8,_decoder_replay_rows=torch.arange(3,13),
         _decoder_replay_offsets=NS(np=np.array(kept)),
         _decoder_replay_dropped_before=NS(np=np.subtract(source,kept)),
         _decoder_replay_common_metadata=NS(num_actual_tokens=11,
              query_start_loc_cpu=torch.tensor(source),is_prefilling=torch.tensor([True,True,False]),
              positions=torch.tensor([*range(90,96),*range(4),128])))
    r._decoder_replay_positions=torch.tensor([93,94,95,0,1,2,3,128])
    r.decoder_replay=NS(context_factory=r._decoder_replay_context,sequence_parallel=False,
                        num_padded_rows=None,rows=r._decoder_replay_rows[:8],num_actual_rows=8,window=3)
    return r,frame,QueryRows(r,dict(start=2,window=3))


class ReplayTests(unittest.TestCase):
    def test_owner_and_position_preserved(self):
        r,frame,axis=fixture()
        self.assertEqual(axis.spans(frame,1,11)[0],Span('alpha',0,6))
        expected=(Span('alpha',0,3),Span('beta',3,7),Span('gamma',7,8))
        self.assertEqual(axis.spans(frame,2,8),expected)
        self.assertEqual(axis.spans(frame,3,8),expected)
        self.assertEqual(axis.report()['counts']['excluded_rows'],6)
        self.assertNotIn('alpha',str(axis.report()))
        with self.assertRaisesRegex(ValueError,'REPLAY_ORDER'):
            axis.spans(frame,0,11)
        axis.clear()
        r.decoder_replay.rows=None
        self.assertEqual(axis.spans(frame,3,11)[2],Span('gamma',10,11))

    def test_reject_stale_ambiguous_and_wrong_replay(self):
        def stale(r):
            r.decoder_replay.rows=r.decoder_replay.rows.clone()
        cases=[stale,lambda r:r._decoder_replay_positions.fill_(0),
               lambda r:r._decoder_replay_rows.fill_(6),
               lambda r:r._decoder_replay_rows.__setitem__(1,5),
               lambda r:r._decoder_replay_offsets.np.__setitem__(1,2),
               lambda r:r._decoder_replay_dropped_before.np.__setitem__(1,4),
               lambda r:r.input_batch.req_ids.reverse(),
               lambda r:r.num_prompt_logprobs.clear(),
               lambda r:setattr(r.decoder_replay,'num_actual_rows',7),
               lambda r:setattr(r.decoder_replay,'sequence_parallel',True),
               lambda r:setattr(r.decoder_replay,'context_factory',object()),
               lambda r:setattr(r,'decoder_replay',None)]
        for change in cases:
            r,frame,axis=fixture()
            change(r)
            with self.subTest(change=change),self.assertRaises(ValueError):
                axis.spans(frame,3,8)
        r,frame,axis=fixture()
        with self.assertRaisesRegex(ValueError,'V1_LOCAL_MAP'):
            axis.spans(frame,1,8)
        axis.spans(frame,3,8)
        r.decoder_replay.rows=r._decoder_replay_rows[:8]
        with self.assertRaisesRegex(ValueError,'MAP_CHANGED'):
            axis.spans(frame,3,8)

    def test_real_producers_both_axes_and_next_step(self):
        sim=Run(name='b3.row9.quant_saturation')
        r=sim.runner
        r._decoder_replay_rows=torch.tensor([1,2,99])
        r._decoder_replay_positions=torch.tensor([10,23])
        r._decoder_replay_offsets=NS(np=np.array([0,1,2]))
        r._decoder_replay_dropped_before=NS(np=np.array([0,1,1]))
        r._decoder_replay_num_actual_tokens=r._decoder_replay_num_tokens=2
        r._decoder_replay_context=object()
        r._decoder_replay_common_metadata=NS(num_actual_tokens=3,query_start_loc_cpu=torch.tensor([0,2,3]),
                                             is_prefilling=torch.tensor([True,False]),positions=torch.tensor([9,10,23]))
        r.num_prompt_logprobs={}
        replay=r.decoder_replay=NS(context_factory=r._decoder_replay_context,window=1,rows=r._decoder_replay_rows[:2],
                                    sequence_parallel=False,num_actual_rows=2,num_padded_rows=None)
        sim.hooks.query_rows=QueryRows(r,dict(start=2,window=1))
        def execute(schedule):
            r._prepare_inputs(schedule,r.num_scheduled_tokens.np)
            for i,layer in enumerate(sim.layers):
                x=sim.input if i<2 or replay.rows is None else sim.input.index_select(0,replay.rows)
                a=layer.self_attn
                cv=a.dsa_attn.dsa_attn.impl.cv_wq_b
                q,s=cv.quantize(x)
                cv.matmul(q,s)
                if a.indexer:
                    m=a.indexer.wq_b
                    m.quant_method.quant_method.apply(m,x)
        r.execute_model=execute
        sim.hooks.attach()
        try:
            sim.run()
            replay.rows=None
            sim.run()
        finally:
            sim.hooks.detach()
        result=sim.hooks.report()
        self.assertEqual(result['query_axis']['counts'],dict(full_reads=9,full_rows=27,
                         compacted_steps=1,compacted_reads=3,compacted_rows=6,excluded_rows=3))
        self.assertEqual(result['events']['valid_rows_read'],33)
        self.assertTrue(result['idle'])
