"""Observation of input rows does not grant a write or establish final tokens."""
from types import SimpleNamespace as NS
import unittest
from dataclasses import replace

import numpy as np

from fault_injection.b3 import readonly_v2_rows as observe


def attempt():
    return observe.RequestAttempt('boot', 4, 0, 7, 'target', 'target.dq', 'req', 3, 1, 12, 5)


class ForwardRanges(unittest.TestCase):
    def setUp(self):
        self.runner = NS(req_states=NS(req_id_to_index={'b': 8, 'a': 0},
                                       index_to_req_id={0: 'a', 8: 'b'}))
        self.batch = NS(req_ids=['b', 'a'], num_reqs=2,
                        num_scheduled_tokens=np.array([6, 2]),
                        idx_mapping_np=np.array([8, 0]),
                        query_start_loc_np=np.array([0, 6, 8, 12]),
                        cu_num_logits_np=np.array([0, 6, 7]),
                        num_tokens=8, num_tokens_after_padding=12, num_draft_tokens=5)

    def observed(self):
        rows = observe.request_rows(self.runner, self.batch)
        self.assertEqual('UNKNOWN', rows['token_row_status'])
        return observe.forward_ranges(self.runner, self.batch, rows)

    def test_padded_logits_are_not_request_rows(self):
        partial = self.observed()
        self.assertEqual('PARTIAL', partial['status'])
        self.assertEqual([6, 8], partial['ranges'][1]['forward'])
        self.assertEqual([6, 7], partial['ranges'][1]['logits'])
        self.assertEqual(8, partial['ranges'][0]['slot'])
        self.batch.cu_num_logits_np[1] = 4
        self.assertEqual('UNKNOWN', self.observed()['status'])
        self.batch.cu_num_logits_np[1] = 6
        self.runner.req_states.index_to_req_id[8] = 'reused'
        self.assertEqual('UNKNOWN', self.observed()['status'])

    def test_same_resident_slots_do_not_validate_a_previous_batch(self):
        original=observe.request_rows(self.runner,self.batch)
        self.batch.req_ids.reverse()
        self.batch.idx_mapping_np=self.batch.idx_mapping_np[::-1]
        self.assertEqual(observe.forward_ranges(self.runner,self.batch,original)['reason'],
                         'V2_PREPARED_AXIS_CHANGED')
        self.assertEqual(self.observed()['ranges'][0]['slot'],0)
        current=observe.request_rows(self.runner,self.batch)
        self.runner.req_states.req_id_to_index['b']=4
        self.assertEqual(observe.forward_ranges(self.runner,self.batch,current)['status'],'UNKNOWN')

    def test_return_prefix(self):
        drafts = [61, 62, 63, 64, 65]
        for n in range(6):
            returned = drafts[:n] + [22]
            result = observe.settle_forward(40, drafts, returned, 5-n, returned, returned, 41+n, attempt=attempt())
            self.assertEqual(40+n, result['last_input'])
            self.assertEqual('bonus' if n == 5 else 'correction', result['last_kind'])
            clipped = observe.settle_forward(40, drafts, returned, 5-n, returned, [], 41+n, attempt=attempt())
            self.assertEqual('PARTIAL', clipped['status'])
            self.assertIsNone(clipped['last_input'])
        for output, sent, final, end in (([66, 22], [66, 22], [], 42),
                                         ([61, 22], [61, 22], [22], 42),
                                         ([61, 22], [61, 22], [61, 22], 46),
                                         ([61, -1], [61], [], 42)):
            r = observe.settle_forward(40, drafts, output, 4, sent, final, end, attempt=attempt())
            self.assertEqual('UNKNOWN', r['status'])

    def test_continuous_forward_not_rejected_tail(self):
        old = attempt()
        current = replace(old, sequence=old.sequence + 1)
        d = [61, 62, 63, 64, 65]
        selected = [61, 62, 99]
        result = observe.settle_forward(40, d, selected, 3, selected, selected, 43, attempt=old)
        read = old.previous_position
        self.assertEqual(42, read(result, current, 43, recompute=False))
        for field in ('runner_end', 'scheduled_end', 'final_end', 'last_input', 'computed_end'):
            corrupted = dict(result, **{field: result[field] - 1})
            self.assertIsNone(read(corrupted, current, 43, recompute=False))
        for pos in (42, 44, 46):
            self.assertIsNone(read(result, current, pos, recompute=False))
        self.assertIsNone(read(result, current, 43, recompute=True))
        clipped = observe.settle_forward(40, d, selected, 3, selected, selected[:1], 43, attempt=old)
        self.assertIsNone(read(clipped, current, 43, recompute=False))
        for key, changed in dict(boot='new', generation=5, engine=1, rank=8, role='assistant',
                                 producer='other', request='new', lifetime=4, residence=3,
                                 slot=0, sequence=8).items():
            self.assertIsNone(read(result, replace(current, **{key:changed}), 43, recompute=False))


class CacheObservation(unittest.TestCase):
    def test_unresolved_or_partial_publication(self):
        from dcatpfi_tools.service_transition_evidence import ExternalCacheScope, Transition
        identity = dict(service='s', generation=4, owner='op', action='disable')
        group = ((0, 7, 'b7', 's0'), (1, 3, 'b3', 's1'))
        scope = ExternalCacheScope(**identity, members=group, domain='D', impact='may_change_kv')
        good = [dict(identity, member=m, phase='close', domain='D', local_restored=True,
                     evidence='writer_paths_sealed', private_copy=True,
                     writes_attempted=0, invalid=0, pending=0) for m in group]
        self.assertEqual('KV_CONDITION_ONLY', scope.review('close', good))
        ready = [dict(r, phase='prepare', local_restored=False) for r in good]
        self.assertEqual('KV_CONDITION_ONLY', scope.review('prepare', ready))
        self.assertNotEqual('KV_CONDITION_ONLY', scope.review('close', ready))
        self.assertEqual('MEMBER_MISMATCH', scope.review('close', good[::-1]))
        self.assertEqual('MEMBER_MISMATCH', scope.review('close', good[:1]))
        for key, wrong in dict(owner='z', service='s1', generation=3, domain='E', pending=1,
                               local_restored=False, evidence='invariant_proven', member=group[0],
                               invalid=1, writes_attempted=1, private_copy=False).items():
            self.assertNotEqual('KV_CONDITION_ONLY',
                                scope.review('close', [good[0], dict(good[1], **{key: wrong})]), key)
        keep = replace(scope, impact='kv_invariant')
        valid = [dict(row, evidence='invariant_proven', writes_attempted=2) for row in good]
        self.assertEqual('KV_CONDITION_ONLY', keep.review('close', valid))
        with self.assertRaisesRegex(ValueError, 'EXTERNAL_KV_ISOLATION_UNPROVEN'):
            Transition(**identity, prefix=True, ranks=(7, 3), external=True, affects_cache=True)


class RoleObservation(unittest.TestCase):
    def test_separate_scale_causes(self):
        from fault_injection.b3.service_admission import observe_role
        from fault_injection.b3.service_catalogue import variant, SCALE_PREDECESSOR
        transfer = 'b3.row31.scale_transfer_corruption'
        act = attempt()
        frame = dict(role='target', phase='verify', position_proven=True, attempt=act,
                     trigger=True, producer='target.dq', predecessor=True)
        edge = dict(variant=variant(SCALE_PREDECESSOR, 'q4'), model='q4',
                    consumer='quantized_product', reader='npu_quant_matmul',
                    producer='target.dq', present=True, attempt=act, operand_read=True,
                    separate=True, control_reader_unchanged=True)
        def use(name=SCALE_PREDECESSOR, **kw):
            args=dict(deployment_ok=True, frame=frame, edge=edge, cache='KV_CONDITION_ONLY')
            result=observe_role(name, 'q4', **dict(args, **kw))
            self.assertFalse(result['write_authorized'])
            return result['decision']
        self.assertEqual('MATCH', use())
        self.assertEqual('BLOCKED', use(transfer))
        self.assertEqual('MATCH', use(transfer,edge=dict(edge,variant=variant(transfer, 'q4'))))
        self.assertEqual('NOT_APPLICABLE', use(edge=dict(edge,present=False)))
        assistant = replace(act, role='assistant')
        self.assertEqual('SKIP', use(frame=dict(frame, role='assistant', attempt=assistant),
                                     edge=dict(edge, attempt=assistant)))
        for values in (dict(predecessor=False),dict(phase='rejected_tail'),dict(trigger=False)):
            self.assertEqual('SKIP', use(frame=dict(frame,**values)))
        for values in (dict(operand_read=False), dict(producer='assistant.dq'),
                       dict(attempt=replace(act,slot=13)),dict(reader='other'),
                       dict(separate=False),dict(control_reader_unchanged=False)):
            self.assertEqual('BLOCKED', use(edge=dict(edge,**values)))
        self.assertEqual('BLOCKED', use(deployment_ok=False))
        self.assertEqual('BLOCKED', use(cache='INCOMPLETE_IO'))


class TargetJoin(unittest.TestCase):
    def setUp(self):
        from dcatpfi_tools.service_transition_evidence import ExternalCacheScope
        from fault_injection.b3.service_catalogue import variant, SCALE_PREDECESSOR
        self.act=replace(attempt(),slot=2)
        self.name=SCALE_PREDECESSOR
        self.runner=NS(req_states=NS(req_id_to_index={'req':2,'other':0},
                                     index_to_req_id={2:'req',0:'other'}))
        batch=NS(req_ids=['req','other'],num_reqs=2,num_scheduled_tokens=np.array([6,1]),
                 idx_mapping_np=np.array([2,0]),query_start_loc_np=np.array([0,6,7,12]),
                 cu_num_logits_np=np.array([0,6,7]),num_tokens=7,num_tokens_after_padding=12,
                 num_draft_tokens=5)
        roster=((0,7,'boot','lane1'),(0,3,'peer','lane2'))
        shared=dict(service='s',owner='op',domain='D')
        scope=ExternalCacheScope(**shared,generation=4,action='disable',members=roster,
                                 impact='may_change_kv')
        def receipts(phase):
            return [dict(shared,member=r,phase=phase,generation=4,action='disable',
                         invalid=0,pending=0,local_restored=phase=='close',writes_attempted=0,
                         evidence='writer_paths_sealed',private_copy=True) for r in roster]
        self.receipt=dict(shared,attempt=self.act,drafts=[61,62,63,64,65],returned=[61,62,99],
                          rejected=3,computed_end=43,scheduled=[61,62,99],final=[61,62,99],
                          recompute=False,trigger=True)
        self.edge=dict(shared,attempt=self.act,position=42,operand_read=True,model='q4',
                       reader='npu_quant_matmul',producer='target.dq',consumer='quantized_product',
                       present=True,variant=variant(self.name,'q4'),separate=True,
                       control_reader_unchanged=True)
        self.kw=dict(scope=scope,prepare=receipts('prepare'),close=receipts('close'),
                     runner=self.runner,batch=batch,rows=observe.request_rows(self.runner,batch),
                     positions=[40,41,42,43,44,45,2],edge=self.edge,receipt=self.receipt)

    def use(self,**kw):
        from tools.service_validation.projection_evidence import observe_target_read
        r=observe_target_read(self.name,'q4',deployment_ok=True,**dict(self.kw,**kw))
        self.assertFalse(r['qualified'] or r['write_authorized'])
        return r

    def test_rejection_stop_and_control_reader(self):
        r=self.use()
        self.assertEqual((r['decision'],r['previous_input'],r['last_input']),('MATCH',41,42))
        for pos in (43,44,45):
            self.assertEqual(self.use(edge=dict(self.edge,position=pos))['reason'],'REJECTED_DRAFT')
        self.receipt['final']=[61]
        self.assertEqual(self.use()['reason'],'UNCOMMITTED_OUTPUT')
        self.assertEqual(self.use(edge=dict(self.edge,position=40))['decision'],'SKIP')
        self.receipt['final']=self.receipt['scheduled']
        self.edge['control_reader_unchanged']=False
        self.assertEqual(self.use()['reason'],'SHARED_READER_UNPROVEN')

    def test_cross_step_and_recompute(self):
        self.edge['position']=40
        old=replace(self.act,sequence=self.act.sequence-1)
        prior=observe.settle_forward(37,[4,4,4,4,4],[4,4,9],3,[4,4,9],[4,4,9],40,attempt=old)
        prior.update(service='s',domain='D',owner='op')
        self.assertEqual(self.use(prior=prior)['previous_input'],39)
        for bad in (dict(prior,domain='other'),dict(prior,attempt=replace(old,residence=7)),
                    dict(prior,attempt=replace(old,role='assistant')),dict(prior,status='PARTIAL')):
            self.assertEqual(self.use(prior=bad)['decision'],'SKIP')
        self.receipt['recompute']=True
        self.assertEqual(self.use(prior=prior)['decision'],'SKIP')

    def test_all_members_and_same_attempt(self):
        for phase in ('prepare','close'):
            items=self.kw[phase]
            for field,bad in dict(pending=1,invalid=1,writes_attempted=1,private_copy=False,
                                  generation=5,domain='D2').items():
                broken=[items[0],dict(items[1],**{field:bad})]
                self.assertEqual(self.use(**{phase:broken})['decision'],'BLOCKED')
        who=replace(self.act,role='assistant')
        self.assertEqual(self.use(edge=dict(self.edge,attempt=who),
                                  receipt=dict(self.receipt,attempt=who))['decision'],'SKIP')
        self.assertEqual(self.use(edge=dict(self.edge,attempt=replace(self.act,slot=4)))['reason'],
                         'ATTEMPT_DRIFT')
        self.assertEqual(self.use(positions=[40,41,42,44,43,45,2])['reason'],'FORWARD_POSITION_AXIS')
        self.kw['batch'].req_ids.reverse()
        self.assertEqual(self.use()['reason'],'V2_PREPARED_AXIS_CHANGED')
