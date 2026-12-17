"""Two API admission and cache receipts, built without issuing a control call."""
from copy import deepcopy
from dataclasses import replace
import unittest

from dcatpfi_tools.service_replicas import capture_id
from dcatpfi_tools.service_transition_evidence import review_replicas
from replica_cycle import cycle
from test_replica_encoder import visual_sample, check
from test_replica_cycle import Q, V, sample


def dual(proof, outcome='applied', *, startup=None):
    ctx, census, engines, trace = deepcopy(proof)
    w = len(ctx.ranks)//2
    if startup is None:
        census.update(apis=[0, 1], api_count=2, phase='startup', lb='internal',
                      api_roster={i: dict(pid=25+i, boot=str(i)*32) for i in (0, 1)},
                      width=w, profile='q4' if w <= 2 else 'v41', run='f'*32,
                      development_only=w==1, port=8181 if w <= 2 else 8020)
        census['operation'] = capture_id(census, 'startup')
    else:
        census = startup
    ctx = replace(ctx, service=census['run'], prefix=census['prefix'])
    stamp = dict(ctx.stamp(), port=census['port'], coordinator='coordinator-lease-1',
                 operation='switch', launch=census['operation'])
    api = [dict(stamp, api=i, ticket='hold-%d' % i, ok=True, **info)
           for i, info in sorted(census['api_roster'].items())]
    closed = [dict(row, stage='closed', ready=True, held=True, ack=i+1, streams=0, submissions=0,
                   accepted=0, pending_outputs=0, cancellations=0, pending_admissions=0)
              for i, row in enumerate(api)]
    trace['ingress'] = dict(stamp, exclusive=True, roster_locked=True, closed=True,
                            receipts=closed[::-1], sequence=3)
    stages = ('reserve', 'drained', outcome, 'release_ready', 'resume', 'verified')
    for i, stage in enumerate(stages):
        for e in trace[stage]:
            e.update(stamp, dispatches=1, roster_locked=True, ep=census['ep'],
                     tp=census['tp'][e['engine']])
            e['send'] += 2 + (2 if i > 2 else 0)
            e['reply'] += 2 + (2 if i > 2 else 0)
            for worker in e.get('workers', ()):
                worker.update(ctx.stamp(), boot=census['boots'][worker['rank']],
                              async_scheduling=census['async_scheduling'])
    trace['reopen'] = dict(stamp, sequence=30, verified_both=True, decision='same',
                           roster_locked=True, receipts=[
        dict(row, stage='reopened', continuous_hold=True, decision='same', ack=31+i)
        for i, row in enumerate(api)])
    if 'encoder' in trace[outcome][0]:
        for event in trace[outcome]:
            event.update(encoder_resets=1, mm_resets=1, mm_dependency_checked=True,
                         receiver_affected=True, receiver_isolated=True, old_receiver_entries=0)
        trace['reopen']['renderer'] = [
            dict(row, stage='renderer', ack=16+i, held=True, affected=True,
                 invalidated=True, name=trace[outcome][0]['name'], model=census['profile'],
                 pending_readers=0, engine_broadcasts=0, reusable_entries=0)
            for i, row in enumerate(api)]
    return ctx, census, engines, trace


class TwoEntrances(unittest.TestCase):
    def test_closed_before_dispatch_and_held_until_both_engines_ack(self):
        for tp in (Q, V):
            for action, status in [('enable','applied'), ('enable','no_write'),
                                   ('enable','rolled_back'), ('disable','applied')]:
                args = dual(sample(tp, action, status), status)
                result = cycle(*args, outcome=status)
                self.assertEqual((result['apis'], result['engines'], result['workers']),
                                 (2, 2, len(tp[0])*2))
                self.assertFalse(result['resume_allowed'] or result['qualification_granted'])
                with self.assertRaises(ValueError):
                    review_replicas(*args[:3], args[3][status], stage=status)
                args[3]['ingress']['receipts'].pop()
                with self.assertRaisesRegex(ValueError, 'API_COUNT'):
                    cycle(*args, outcome=status)

    def test_downgrade_or_unknown_roster(self):
        for key, value in [('apis',[0]), ('apis',[False, True]), ('apis',[0,1,2]),
                           ('api_count',1), ('lb','external'), ('phase','shutdown'),
                           ('port',8182), ('run','a'*32), ('api_roster',None)]:
            args = dual(sample(Q))
            args[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                cycle(*args, outcome='applied')
        args = dual(sample(V))
        args[1]['api_roster'][1]['pid'] = args[1]['api_roster'][0]['pid']
        with self.assertRaisesRegex(ValueError,'API_PROCESS'):
            cycle(*args, outcome='applied')

    def test_missing_stale_or_late_api(self):
        for phase in ('ingress','reopen'):
            changes = [('owner','other'),('boot','stale'),('coordinator','second'),
                       ('pid',999),('api',False),('launch','old'),('service','other'),
                       ('generation',4),('operation','duplicate'),('ok',False),('port',8020)]
            if phase == 'ingress':
                changes.extend([('submissions',1), ('pending_admissions',1), ('ack',3),
                                ('held',False), ('ready',False), ('cancellations',1),
                                ('accepted',1), ('streams',1), ('pending_outputs',1)])
            else:
                changes.extend([('continuous_hold',False), ('decision','late'),
                                ('ack',30), ('ticket','old')])
            for key, value in changes:
                args = dual(sample(Q))
                args[3][phase]['receipts'][0][key] = value
                with self.subTest(phase=phase,key=key), self.assertRaises(ValueError):
                    cycle(*args, outcome='applied')
            args = dual(sample(V))
            rows = args[3][phase]['receipts']
            rows[1] = deepcopy(rows[0])
            with self.assertRaises(ValueError):
                cycle(*args, outcome='applied')

    def test_one_coordinator_and_one_send(self):
        for phase in ('reserve', 'drained', 'applied', 'release_ready', 'resume', 'verified'):
            for field, value in [('dispatches',2), ('dispatches',True), ('roster_locked',False),
                                 ('coordinator','second'), ('port',8181), ('launch','expired')]:
                args = dual(sample(V))
                args[3][phase][0][field] = value
                with self.subTest(phase=phase,field=field), self.assertRaises(ValueError):
                    cycle(*args, outcome='applied')
        for stage, field in [('ingress','exclusive'), ('ingress','roster_locked'),
                             ('reopen','verified_both'), ('reopen','roster_locked')]:
            args = dual(sample(Q))
            args[3][stage][field] = False
            with self.assertRaises(ValueError):
                cycle(*args, outcome='applied')

    def test_separate_renderer_receiver_encoder_and_prefix(self):
        for model in ('q4','v41'):
            for prefix in (True, False):
                for act, state in [('enable','applied'),('disable','applied'),('enable','rolled_back')]:
                    args = dual(visual_sample(model,act,state,prefix),state)
                    out = check(model,args,state)
                    self.assertTrue(out['processor_reset_proven'])
                    self.assertFalse(out['device_execution_proven'] or out['resume_allowed'])
                    local = args[3]['reopen']['renderer'][0]
                    local.update(affected=False, invalidated=False, no_result_alias=True,
                                 source_input_unchanged=True)
                    receiver = args[3][state][0]
                    receiver.update(receiver_affected=False, mm_resets=0,
                                    receiver_input_unchanged=True, no_receiver_result_alias=True)
                    out = check(model,args,state)
                    self.assertEqual(out['renderer_invalidations'], [1])
                    self.assertFalse(out['processor_reset_proven'])
                    receiver['receiver_input_unchanged'] = False
                    with self.assertRaisesRegex(ValueError,'RECEIVER_SCOPE_UNKNOWN'):
                        check(model,args,state)
                    receiver['receiver_input_unchanged'] = True
                    local['no_result_alias'] = False
                    with self.assertRaisesRegex(ValueError,'RENDERER_SCOPE_UNKNOWN'):
                        check(model,args,state)

    def test_vision_request_held_by_one_worker(self):
        for tp in (Q, ((7,),(11,))):
            for action,outcome in [('enable','applied'),('disable','applied'),('enable','rolled_back')]:
                for stage in ('drained', outcome):
                    for engine in (0,1):
                        args=dual(visual_sample('q4',action,outcome,False,members=tp),outcome)
                        event=next(row for row in args[3][stage] if row['engine']==engine)
                        cache=event['workers'][-1]['encoder']
                        check('q4',args,outcome)
                        cache['request_inputs']=1
                        with self.assertRaisesRegex(ValueError,'REQUEST_INPUTS'):
                            check('q4',args,outcome)
                        cache['request_inputs']=0
                        event['encoder']['counts']['reader_links']=1
                        with self.assertRaisesRegex(ValueError,'SCHEDULER_READERS'):
                            check('q4',args,outcome)

    def test_reject_native_fanout_and_stale_caches(self):
        for model in ('q4','v41'):
            for field, value in [('encoder_resets',2), ('mm_resets',2), ('mm_resets',0),
                                 ('receiver_isolated',False), ('old_receiver_entries',1)]:
                args = dual(visual_sample(model))
                args[3]['applied'][0][field] = value
                with self.subTest(field=field), self.assertRaises(ValueError):
                    check(model,args)
            for field, value in [('engine_broadcasts',2), ('api',1), ('pid',999), ('ack',15),
                                 ('ack',18), ('reusable_entries',1),('pending_readers',1),
                                 ('held',False), ('affected',None),('ok',False)]:
                args = dual(visual_sample(model))
                args[3]['reopen']['renderer'][0][field] = value
                with self.subTest(field=field), self.assertRaises(ValueError):
                    check(model,args)
            args = dual(visual_sample(model))
            args[3]['reopen']['renderer'].pop()
            with self.assertRaisesRegex(ValueError,'RENDERER_COUNT'):
                check(model,args)
