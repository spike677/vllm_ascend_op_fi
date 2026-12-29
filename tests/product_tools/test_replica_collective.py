"""Synthetic two-group communication receipts. No hardware and no dynamic loader."""
import struct
import unittest

import torch

from collective_abi import SOURCES
from replica_collective import _digest, review_tp_sum, _payload, MAX_ELEMENTS
from test_replica_routes import reductions, reduction, Q, V


def documents(tp=Q, both=False):
    def library(name, symbol, digest):
        return dict(path='/fixture/' + name, requested=symbol, nearest=symbol,
                    sha256=digest*64, build_id=None)
    def provider(lib):
        return {k: lib[k] for k in ('path', 'sha256', 'build_id')}
    hccl = library('libhccl.so', 'HcclAllReduce', '1')
    acl = library('libascendcl.so', 'aclrtSynchronizeStream', '2')
    target = dict(image='fixture', cann='fixture', torch_npu='fixture', headers={}, abi_check='fixture')
    abi = dict(target, libraries={'libhccl.so': hccl, 'libascendcl.so': acl},
               arithmetic={'blue': dict(elf='3'*64), 'b3': dict(elf='4'*64)})
    build = dict(target, wheel='a'*64, source=SOURCES['blue'][0], divisor=127,
                 algorithm='blue_quant_bf16', control_family='blue_hccl',
                 transport_compiled=True, elf=dict(path='/fixture/local.so', sha256='5'*64))
    reports = reductions(tp)
    boots = {rank: 'worker-' + str(rank) for rank in tp[0]+tp[1]}
    for r in reports:
        rank, engine = r['rank'], r['engine']
        if engine == 1:
            if not both:
                continue
            r['calls'].append(reduction(tp[1], 21, False))
        c = r['calls'][engine]
        seq = c['sequence']
        group_id = 'tp' + str(engine)
        c.update(stream='s', argument='p', caller='x', group_id=group_id, layer=4, round='forward')
        # Per rank scaling, not a shared maximum. Include a zero data rank.
        scale = 0 if rank == tp[0][0] else (rank + 1)
        original = torch.tensor([-0., 0.5, 1.5, 127., -1.5, -127., -0.5, 2.25],
                                dtype=torch.bfloat16).repeat(4, 1) * scale
        # Re-evaluate the actual BF16 input with the nearest-even reference.
        step = original.float().abs().max().item()/127
        sent = ((original.float()/step).round().clamp(-128, 127)*step).bfloat16() if scale else original.clone()
        c['native'] = dict(
            binding=('op1', 2, engine, tp[engine], seq), run='service', boot=boots[rank], rank=rank,
            site='projection', communicator='TP', members=tp[engine], group_id=group_id, layer=4, round='forward',
            image='fixture', wheel=build['wheel'], source=build['source'], elf=dict(build['elf']),
            algorithm=build['algorithm'], provider=provider(hccl), sync_provider=provider(acl),
            sync='aclrtSynchronizeStream', symbol='HcclAllReduce', resolved_at_call=True,
            load_order_verified=True, op='SUM', dtype='BF16', tp_sequence=seq, invocations=1,
            stream='s', call_id='c', caller='x', private='p', recv='p', send_buffer='p',
            count=32, original=original, send=sent, step_fp32=struct.pack('>f',step).hex(),
            send_sha256=_digest(sent), original_unchanged_sha256=_digest(original),
            quantized_at=1, send_at=2, complete_at=3, read_at=4, audit_at=5, return_code=0,
            completion_ok=True, completion_stream='s', completion_call='c', reader='post',
            read_origin='p', read_call='c', read_sha256='b'*64, recv_sha256='b'*64,
            private_released=True)
    return ('service', tp, boots, reports), dict(operation='op1', generation=2, abi=abi,
                                                build=build, consumers={'projection': 'post'})


class TPReceipts(unittest.TestCase):
    def test_zero_rank_channel_quant_and_dummy(self):
        for tp in (Q,V):
            args, kws = documents(tp)
            result = review_tp_sum(*args, **kws)
            a, b = result['groups']
            self.assertTrue(a['observed_delta'])
            self.assertEqual(a['comparisons'][0]['changed_by_rank'][0], 0)
            self.assertEqual(a['other_calls'][0][1], 'FRAMEWORK_CHANNEL_MAX_INT8_SUM')
            self.assertFalse(b['comparisons'] or result['all_groups_changed'] or result['native_proven']
                             or result['network_encoding_proven'] or result['qualification_granted'])

    def test_two_active_groups_have_independent_forward_sequences(self):
        for tp in (Q, V):
            args, kws = documents(tp, both=True)
            result = review_tp_sum(*args, **kws)
            self.assertTrue(result['all_groups_changed'])
            self.assertEqual([g['comparisons'][0]['sequence'] for g in result['groups']], [10, 21])
            args[-1][-1]['calls'][1]['native']['binding'] = ('op1', 2, 0, tp[0], 10)
            with self.assertRaisesRegex(ValueError, 'CALL_BINDING'):
                review_tp_sum(*args, **kws)

    def test_independent_groups_cannot_borrow_other_engine(self):
        for i in (1,-1):
            args, kws = documents()
            args[-1][i]['calls'][-1]['native'] = args[-1][0]['calls'][0]['native']
            with self.assertRaisesRegex(ValueError, 'UNRELATED_CALL'):
                review_tp_sum(*args, **kws)
        with self.assertRaisesRegex(ValueError, 'MULTIPLE_MEMBERS'):
            args, kws = documents()
            review_tp_sum('service', ((7,), (12,)), *args[2:], **kws)

    def test_native_operands_and_complete_reader(self):
        for field, value in [
            ('rank', 8), ('site', 'other'), ('members', Q[0][::-1]), ('communicator','EP'),
            ('count', 31), ('send_buffer','x'), ('recv','independent'), ('group_id','tp1'),
            ('invocations', 2), ('step_fp32','ffffffff'), ('layer', 5), ('boot','other'),
            ('completion_stream','s2'), ('completion_call','c2'), ('completion_ok',False),
            ('complete_at',4), ('read_at',6), ('return_code',1), ('read_call','other'),
            ('op','MAX'), ('dtype','INT8'), ('read_origin','x'), ('reader','unrelated'),
            ('private_released',False), ('read_sha256','e'*64), ('resolved_at_call',False),
            ('symbol','other'), ('provider',{}), ('sync_provider',{}), ('elf',{}),
            ('load_order_verified',False), ('algorithm','b3_quant_bf16')]:
            args, kws = documents()
            args[-1][1]['calls'][0]['native'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                review_tp_sum(*args, **kws)

    def test_same_hash_for_other_implementation_never_sufficient(self):
        for field, value in [('source', SOURCES['b3'][0]), ('divisor',1),
                             ('control_family','b3_hccl'), ('transport_compiled',False),
                             ('elf',dict(path='/fixture/test.so',sha256='3'*64))]:
            args, kws = documents()
            kws['build'][field] = value
            with self.assertRaisesRegex(ValueError, 'ALGORITHM_BUILD'):
                review_tp_sum(*args, **kws)

    def test_argument_scale_and_reused_metadata(self):
        for mode in ('bits', 'missing', 'different', 'wrong_round'):
            args, kws = documents()
            c = args[-1][0]['calls'][0]
            event = c['native']
            if mode == 'bits':
                # Signed zeros must remain unmodified on an all-zero rank.
                event['send'].zero_()
                event['send_sha256'] = _digest(event['send'])
            if mode == 'missing': del c['native']
            if mode == 'different': event.update(recv_sha256='c'*64, read_sha256='c'*64)
            if mode == 'wrong_round': c['round'] = event['round'] = 'old'
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                review_tp_sum(*args, **kws)

    def test_storage_limit_is_per_operand(self):
        for width, fit in ((2048,16384),(5120,6553)):
            self.assertEqual(MAX_ELEMENTS//width, fit)
            with self.assertRaisesRegex(ValueError, 'PHYSICAL_COUNT'):
                _payload(dict(count=width*(fit+1)), (fit+1,width))
