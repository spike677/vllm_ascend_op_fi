"""Synthetic MRV2 state and device tensor receipts. No trial entitlement."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from fault_injection.b3 import service_v41_v2_rows as view


def sample(*, trim_cut=True, peer=False, dummy=False):
    cut = 4
    cfg = NS(sliding_window=3, kv_source_layer_ids=[0, cut],
             engram_layer_ids=[] if trim_cut else [cut])
    layer = NS(write_kv=object(), self_attn=NS(v41_impl=NS(swa_prefix='first.swa')))
    body = NS(start_layer=0, end_layer=8, layers={cut: layer}, config=cfg,
              use_sequence_parallel=False, decoder_replay_start=cut + int(not trim_cut),
              _run_replay_layers=object())
    replay = NS(window=3, rows=None, num_padded_rows=None, sequence_parallel=False,
                run_layers=body._run_replay_layers, context_factory=None,
                write_batch_kv=layer.write_kv if trim_cut else None,
                first_swa_prefix='first.swa' if trim_cut else None)
    body.decoder_replay_layers = replay
    parallel = NS(prefill_context_parallel_size=1, decode_context_parallel_size=1,
                  pipeline_parallel_size=1, use_ubatching=False, data_parallel_size=2)
    state = NS(layers=replay, config=NS(parallel_config=parallel), forward_context=object(),
               metadata_ready=None, replay_pcp_context=None, metadata={'first.swa': object()},
               first_swa_builder=(0, ['first.swa'], None) if trim_cut else None,
               keeps_rows=np.array([True, False, peer], dtype=bool))
    # Request slots in the scheduler differ from their order in the batch.
    owner = NS(model=NS(decoder_replay_layers=replay), decoder_replay=None, decoder_replay_state=state,
               _replay_start_np=np.array([2, 9, 4]), _replay_start=NS(gpu=torch.tensor([4, 2, 0])))
    batch = NS(num_reqs=3, req_ids=['a','b','c'], num_tokens=11, num_tokens_after_padding=12,
               is_dummy=dummy, query_start_loc_np=np.array([0,5,10,11]),
               query_start_loc=torch.tensor([0,5,10,11]), idx_mapping_np=np.array([2,0,1]),
               idx_mapping=torch.tensor([2,0,1]), is_prefilling_np=np.array([True,True,False]),
               positions=torch.tensor([6,7,8,9,10,3,4,5,6,7,11,0]), seq_lens=torch.tensor([11,8,12]),
               is_padding=torch.tensor([dummy]*11+[True]))
    state.num_actual_tokens = 0 if dummy else 11 if peer else 9
    state.num_tokens = 12 if peer else 9
    state.dp_tokens = torch.tensor([state.num_tokens,8])
    state.rows = torch.tensor([2,3,4,5,6,7,8,9,10,0])
    state.offsets = torch.tensor([0,3,8,9])
    state.dropped_before = NS(np=np.array([0,2,2,2]), gpu=torch.tensor([0,2,2,2]))
    state.padding = torch.zeros(9, dtype=torch.bool)
    state.positions = torch.tensor([8,9,10,3,4,5,6,7,11])
    state.replay_start = torch.tensor([8,2,9])
    replay.context_factory = state.forward_context
    if not peer:
        replay.rows = state.rows[:9]
        replay.num_actual_rows = state.num_actual_tokens
    context = NS(attn_metadata=state.metadata, dp_metadata=NS(num_tokens_across_dp_cpu=state.dp_tokens.clone()),
                 is_padding=batch.is_padding if peer else state.padding)
    return owner, body, batch, context


class ReplayV2(unittest.TestCase):
    def bind(self, **opts):
        owner, body, batch, ctx = sample(**opts)
        with patch.object(view, '_stack'):
            reader = view.V2ReplayRows(owner, body)
        def observe():
            return reader.observe(batch, dp_index=0, original_execution=torch.tensor([12,12]), context=ctx)
        self.batch, self.ctx, self.owner, self.body = batch, ctx, owner, body
        self.s = owner.decoder_replay_state
        return observe

    def test_cut_writes_all_then_keeps_a_suffix(self):
        step = self.bind()()
        self.assertEqual(step.mode, 'local')
        self.assertEqual(step.axis(4, full_kv=True).valid(), 11)
        self.assertEqual(step.axis(4).valid(), 9)
        self.assertEqual(step.axis(4).floor, (4,2,0))
        self.assertEqual(step.axis(5).floor, (8,2,9))
        self.assertEqual(step.axis(5).source_rows, tuple(range(2,11)))
        self.assertEqual(step.axis(5).positions, (8,9,10,3,4,5,6,7,11))
        self.assertEqual([(x.sequence,x.start,x.stop) for x in step.axis(5).spans],
                         [('a',0,3), ('b',3,8), ('c',8,9)])
        with self.assertRaisesRegex(ValueError,'FULL_WRITER'):
            step.axis(5,full_kv=True)

    def test_next_layer_has_no_full_writer(self):
        step = self.bind(trim_cut=False)()
        self.assertEqual(step.axis(4), step.original)
        self.assertEqual(step.axis(5).floor, (8,2,9))
        with self.assertRaisesRegex(ValueError,'FULL_WRITER'):
            step.axis(4,full_kv=True)

    def test_unchanged_rows_can_have_new_dp_context(self):
        for dummy in (False, True):
            step = self.bind(peer=True, dummy=dummy)()
            self.assertEqual(step.mode, 'peer_only')
            self.assertEqual(step.axis(1).execution, (12,12))
            self.assertEqual(step.axis(4).execution, (12,8))
            self.assertEqual(step.axis(4).valid(), 0 if dummy else 11)
            self.assertIsNone(step.first_swa)

    def test_no_replay_ignores_stale_gather_buffers(self):
        read = self.bind(peer=True)
        self.s.layers.context_factory = None
        self.s.dp_tokens = None
        self.ctx.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([12,12])
        step = read()
        self.assertEqual(step.mode, 'original')
        self.assertIs(step.axis(4),step.original)

    def test_hole_is_not_a_predecessor(self):
        read = self.bind()
        self.batch.is_padding[3] = True
        self.s.padding[1] = True
        axis = read().axis(4)
        self.assertEqual(axis.valid(), 8)
        self.assertEqual([(s.start,s.stop) for s in axis.spans[:2]],[(0,1),(2,3)])

    def test_bad_witness_or_stale_object_fails(self):
        edits = (
            lambda: setattr(self.s, 'metadata_ready', object()),
            lambda: setattr(self.s.layers, 'rows', self.s.layers.rows.clone()),
            lambda: setattr(self.s.layers, 'sequence_parallel', True),
            lambda: setattr(self.s.layers, 'write_batch_kv', None),
            lambda: setattr(self.s.config.parallel_config, 'prefill_context_parallel_size', 2),
            lambda: setattr(self.owner, 'model', NS(decoder_replay_layers=self.s.layers)),
            lambda: setattr(self.body, 'decoder_replay_layers', object()),
            lambda: setattr(self.owner, 'decoder_replay_state', object()),
            lambda: setattr(self.ctx, 'attn_metadata', self.s.metadata.copy()),
            lambda: self.s.rows.__setitem__(0, 1),
            lambda: self.s.positions.__setitem__(0, 3),
            lambda: self.s.offsets.__setitem__(1, 4),
            lambda: self.s.replay_start.__setitem__(0, 4),
            lambda: self.owner._replay_start.gpu.__setitem__(1, 0),
            lambda: self.s.dropped_before.gpu.zero_(),
            lambda: self.batch.idx_mapping.__setitem__(0, 0),
            lambda: self.batch.query_start_loc.__setitem__(2, 9),
            lambda: self.batch.is_padding.__setitem__(5, True),
            lambda: self.batch.req_ids.__setitem__(1, 'a'),
            lambda: self.s.keeps_rows.__setitem__(2, True),
            lambda: self.ctx.dp_metadata.num_tokens_across_dp_cpu.__setitem__(1, 1),
        )
        for i,edit in enumerate(edits):
            with self.subTest(i=i):
                read = self.bind()
                edit()
                with self.assertRaisesRegex(ValueError,'V2_'):
                    read()

    def test_unreviewed_stack_refused(self):
        owner, body, _, _ = sample()
        with patch.dict(view.sys.modules, {next(iter(view.SOURCES)): None}):
            with self.assertRaisesRegex(ValueError, 'V2_SOURCE'):
                view.V2ReplayRows(owner,body)

    def test_ordered_ep16_with_remote_empty_and_same_tp_local_numbers(self):
        import copy
        from dcatpfi_tools.service_v41_replay import receipt, review
        a = self.bind()
        self.s.dp_tokens[1] = 12
        self.ctx.dp_metadata.num_tokens_across_dp_cpu[1] = 12
        first = a()
        self.bind(peer=True, dummy=True)
        self.s.dp_tokens[:] = torch.tensor([9,12])
        self.ctx.dp_metadata.num_tokens_across_dp_cpu[:] = torch.tensor([9,12])
        with patch.object(view, '_stack'):
            second = view.V2ReplayRows(self.owner,self.body).observe(
                self.batch, dp_index=1, original_execution=torch.tensor([12,12]), context=self.ctx)
        front = dict(run='test',api_count=1,api_index=0,width=8,profile='v41')
        tp = ([12,0,2,4,6,8,10,14], [13,1,3,5,7,9,11,15])
        ep = list(range(16))
        members = {0:[],1:[]}
        rows = []
        for i, group in enumerate(tp):
            for local, r in enumerate(group):
                rep = dict(engine=i, rank=r, run='test', worker_rank=local, world=ep, ep=ep,
                           dp=[g[local] for g in tp], tp=group, profile='v41')
                identity = dict(rank=r, boot=str(r), replica=rep, tp=group, ep=ep, plugin=False,
                    measure=False, profile='v41', hardware='fixture', capacity=128, prefix=True,
                    async_scheduling=True, versions={}, eager=True, software=dict(sha256='cpu'),
                    runtime=dict(model_role='index_query', tp_size=8, dp=2, ep_enabled=True))
                members[i].append(dict(rank=r, boot=str(r), identity=identity))
                rows.append(receipt(identity,[first,second][i],generation=3,ordinal=12))

        def check(records):
            return review(front, members, 'cpu', records, generation=3, ordinal=12)

        outcome = check(rows[::-1])
        self.assertFalse(outcome['control_enabled'] or outcome['qualification_granted'])
        self.assertEqual([v['replay']['valid'] for v in outcome['engines'].values()], [9,0])
        self.assertEqual(outcome['groups'][1], tp[1])
        for invalid in (rows[:-1], rows+[rows[-1]], rows[:-1]+[dict(rows[-1],ordinal=11)],
                        rows[:-1]+[dict(rows[-1],boot='wrong')],
                        rows[:-1]+[dict(rows[-1],generation=2)]):
            with self.assertRaises(ValueError):
                check(invalid)
        damaged = copy.deepcopy(rows)
        for item in damaged[8:]:
            item['replay']['execution'][0] = 8
        with self.assertRaisesRegex(ValueError,'REPLAY_DP'):
            check(damaged)
        # A coherent change on the whole TP group used to bypass the
        # equality check. The first window has its own floor but the same
        # row mapping. An idle partner can change execution, never its rows.
        from fault_injection.b3.environment import fingerprint
        for engine, phase, failure in ((0,'first_swa','FIRST_SWA'),
                                       (1,'replay','NO_LOCAL_CHANGE')):
            for recompute in (False,True):
                damaged = copy.deepcopy(rows)
                for item in damaged:
                    if item['engine'] == engine:
                        axis = item[phase]
                        axis['rows_sha256'] = 'a'*64
                        if recompute:
                            axis['digest'] = fingerprint({k:v for k,v in axis.items() if k!='digest'})
                with self.assertRaisesRegex(ValueError,failure if recompute else 'AXIS_DIGEST'):
                    check(damaged)
        for key, value in (('rank',False), ('engine',False),('schema',1),('generation',True)):
            invalid = copy.deepcopy(rows)
            next(x for x in invalid if x['rank']==0)[key]=value
            with self.assertRaisesRegex(ValueError,'REPLAY_RECEIPT'):
                check(invalid)
        self.assertNotIn('positions',str(rows))
        self.assertNotIn('sequence',str(rows))
        self.assertNotIn('source_rows',str(rows))
        members[1][3]['identity']['replica']['dp'].reverse()
        with self.assertRaisesRegex(ValueError,'DP_COLUMN'):
            check(rows)

    def test_source_positions_and_owner_must_match_even_when_counts_agree(self):
        from dataclasses import replace
        from dcatpfi_tools.service_v41_replay import receipt
        worker = dict(boot='abc',rank=1,replica=dict(run='sample',engine=0))
        def emit(step):
            return receipt(worker,step,generation=1,ordinal=1)
        step = self.bind()()
        emit(step)
        axis = step.replay
        for wrong in (replace(axis,positions=(99,*axis.positions[1:])),
                      replace(axis,source_rows=(0,*axis.source_rows[1:])),
                      replace(axis,spans=(replace(axis.spans[0],sequence='b'),*axis.spans[1:]))):
            with self.assertRaisesRegex(ValueError,'SOURCE_ROW'):
                emit(replace(step,replay=wrong))
        with self.assertRaisesRegex(ValueError,'FIRST_SOURCE'):
            emit(replace(step,first_swa=replace(step.first_swa,floor=(8,9,10))))
        peer = self.bind(peer=True)()
        self.assertNotEqual(peer.original.execution,peer.replay.execution)
        emit(peer)
        wrong = replace(peer.replay,positions=(99,*peer.replay.positions[1:]))
        with self.assertRaisesRegex(ValueError,'PEER_ROWS'):
            emit(replace(peer,replay=wrong))
        read = self.bind()
        self.batch.is_padding[3] = self.s.padding[1] = True
        emit(read())
