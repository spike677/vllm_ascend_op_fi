"""Offline DPLB replay. The scheduler ticket in these fixtures is hypothetical."""
import unittest

from replica_native import review_native_cycle
from test_replica_cycle import sample, Q, V
from test_replica_encoder import visual_sample
from test_replica_frontends import dual
from fault_injection.b3.service_catalogue import PATCH_CAST


def evidence(tp=Q, action='disable', outcome='applied', visual=False):
    profile = 'v41' if tp == V else 'q4'
    proof = (visual_sample(profile, action, outcome, members=tp) if visual
             else sample(tp, action, outcome))
    ctx, census, boots, trace = dual(proof, outcome)
    census['routes'] = {i: dict(websocket=i == 0, background=True) for i in (0, 1)}
    ingress = trace['ingress']
    for row in ingress['receipts']:
        row.update(sealed_at=row['api'], routes_checked=True, jobs={
            k: dict(enabled=v, admission_held=v, registration_complete=v, engine_finished=v,
                    active=0, awaiting_abort=0, pending_delivery=0)
            for k, v in census['routes'][row['api']].items()})
    # Reserve distinct positions for sealing both entrances in the coordinator stream.
    for rows in trace.values():
        for e in rows if type(rows) is list else [rows, *rows['receipts'], *rows.get('renderer', [])]:
            for k in ('send', 'reply', 'ack', 'sequence'):
                if k in e:
                    e[k] += 2
    client = dict(ctx.stamp(), api=1, boot=census['api_roster'][1]['boot'], full_trace=True,
                  **{k: ingress[k] for k in ('launch', 'coordinator', 'operation', 'port')})
    pause = 'pause_generation' if profile == 'q4' else 'pause_scheduler'
    client['wire'] = [[op, i, ['wait', False] if op == pause else []]
                      for op in (pause, 'is_scheduler_paused', 'resume_scheduler',
                                 'is_scheduler_paused') for i in (1, 0)]
    for phase in ('drained', 'resume'):
        client[phase] = dict(id='single-' + phase, broadcasts=1, consensus=phase == 'drained')
        for e in trace[phase]:
            e.update(broadcast_id=client[phase]['id'], pause_observed=phase == 'drained',
                     ticket_checked_in_scheduler=True)
    return (ctx, census, boots, trace), dict(client=client, outcome=outcome,
                                             visual_name=PATCH_CAST if visual else None)


class NativeTests(unittest.TestCase):
    def test_one_client_and_two_entrances(self):
        for tp in (Q, V, ((7,), (11,))):
            for op, state in [('enable', 'applied'), ('disable', 'applied'),
                              ('enable', 'no_write'), ('enable', 'rolled_back')]:
                args, kw = evidence(tp, op, state)
                r = review_native_cycle(*args, **kw)
                self.assertEqual((r['scheduler_calls'], r['workers']), (2, 2 * len(tp[0])))
                self.assertFalse(r['resume_allowed'] or r['qualification_granted'])
            args, kw = evidence(tp, visual=True)
            review_native_cycle(*args, **kw)
            with self.assertRaisesRegex(ValueError, 'VISUAL_REVIEW_REQUIRED'):
                review_native_cycle(*args, **dict(kw, visual_name=None))

    def test_engine_can_report_no_work_with_waiters(self):
        for key in ('requests', 'running', 'waiting', 'pending_submissions', 'active_sequences',
                    'streaming', 'batch_queue', 'async_results', 'cache_readers'):
            for value in (False, 1, None):
                args, kw = evidence(V)
                args[3]['reserve'][0][key] = value
                with self.assertRaisesRegex(ValueError, 'PRE_PAUSE_DRAIN'):
                    review_native_cycle(*args, **kw)

    def test_cancelled_http_can_leave_work(self):
        for kind in ('websocket', 'background'):
            for field in ('active', 'awaiting_abort', 'pending_delivery', 'admission_held',
                          'registration_complete', 'engine_finished'):
                args, kw = evidence()
                job = args[3]['ingress']['receipts'][1]['jobs'][kind]
                job[field] = 1 if type(job[field]) is int else False
                with self.assertRaisesRegex(ValueError, 'JOB'):
                    review_native_cycle(*args, **kw)

    def test_inventory_and_barrier(self):
        for field in ('roster', 'ack', 'job', 'unsupported'):
            args, kw = evidence()
            row = args[3]['ingress']['receipts'][0]
            if field == 'roster':
                del args[1]['routes'][0]
            elif field == 'ack':
                row['sealed_at'] = 3
            elif field == 'job':
                del row['jobs']['background']
            else:
                row['jobs']['websocket']['enabled'] = True
            with self.assertRaises(ValueError):
                review_native_cycle(*args, **kw)

    def test_wire_and_decision(self):
        for change in ('pause', 'resume', 'other', 'miss', 'order', 'verb', 'clear',
                       'type', 'consensus', 'ticket', 'join', 'partial', 'again', 'service'):
            args, kw = evidence()
            client = kw['client']
            w = client['wire']
            if change == 'pause': w.insert(1, w[0])
            if change == 'resume': w.insert(5, w[4])
            if change == 'other': w.insert(2, ['collective_rpc', 0, []])
            if change == 'miss': del w[-1]
            if change == 'order': w[1], w[2] = w[2], w[1]
            if change == 'verb': w[0][0] = 'pause_scheduler'
            if change == 'clear': w[0][2][1] = True
            if change == 'type': w[1][1] = False
            if change == 'consensus': client['resume']['consensus'] = True
            if change == 'ticket': args[3]['resume'][0]['ticket_checked_in_scheduler'] = False
            if change == 'join': args[3]['drained'][1]['broadcast_id'] = 'different'
            if change == 'partial': client['full_trace'] = False
            if change == 'again': client['resume']['broadcasts'] = 2
            if change == 'service': client['port'] = 8182
            with self.subTest(change=change), self.assertRaises(ValueError):
                review_native_cycle(*args, **kw)
