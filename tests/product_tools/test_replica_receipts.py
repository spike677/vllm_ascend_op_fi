"""Incremental, fail-closed dual-engine evidence. No engine is operated."""
from copy import deepcopy
from unittest import TestCase

from dcatpfi_tools.service_transition_evidence import ReplicaReceipts
from test_replica_native import evidence, Q, V


class Pair(TestCase):
    def start(self, tp=Q, action='enable', outcome='applied'):
        args,_=evidence(tp,action,outcome)
        ctx,census,boots,trace=args
        return ReplicaReceipts(ctx,census,boots,trace['ingress']),trace

    def test_all_stages_across_deployments(self):
        for tp in (((7,), (11,)), Q, V):
            for action, outcome in [('enable','applied'),('disable','applied'),
                                    ('enable','no_write'),('enable','rolled_back')]:
                review,trace=self.start(tp,action,outcome)
                for name in ('reserve','drained',outcome,'release_ready','resume','verified','reopen'):
                    self.assertIsNone(review.accept(name,trace[name]))
                self.assertEqual(review.outcome,outcome)
                self.assertIsNone(review.next_stage)
                self.assertIsNone(review.failure)
                with self.assertRaisesRegex(ValueError,'TRANSACTION_CLOSED'):
                    review.accept('resume',trace['resume'])

    def test_second_refusal_and_late_response(self):
        for phase in ('reserve','drained','applied','release_ready','resume','verified'):
            review,trace=self.start()
            while review.next_stage != ('outcome' if phase=='applied' else phase):
                k=review.next_stage if review.next_stage!='outcome' else 'applied'
                review.accept(k,trace[k])
            pair=deepcopy(trace[phase])
            next(r for r in pair if r['engine']==1)['ok']=False
            with self.assertRaisesRegex(ValueError,'STALE_'+phase):
                review.accept(phase,pair)
            failure=review.failure
            with self.assertRaisesRegex(ValueError,'TRANSACTION_CLOSED'):
                review.accept(phase,trace[phase])
            review.uncertain('late reply')
            self.assertEqual(review.failure,failure)

    def test_only_complete_fresh_pairs_can_advance(self):
        for mutation in ('missing','timeout','duplicate','drift','foreign','wrong_order'):
            review,t=self.start()
            review.accept('reserve',t['reserve'])
            next_phase='drained'
            if mutation=='missing':
                t['drained'].pop()
            elif mutation=='timeout':
                review.uncertain('timeout')
            elif mutation=='duplicate':
                next_phase='reserve'
            elif mutation=='drift':
                t['drained'][0]['workers'][0]['boot']='stale'
            elif mutation=='foreign':
                t['drained'][0]['ticket']='unrelated'
            else:
                next_phase='release_ready'
            with self.assertRaises(ValueError):
                review.accept(next_phase,t[next_phase])
            self.assertIsNone(review.next_stage)
            with self.assertRaisesRegex(ValueError,'TRANSACTION_CLOSED'):
                review.accept('applied',t['applied'])

    def test_census_snapshot(self):
        args,_=evidence(Q,'disable','applied')
        ctx,census,boots,trace=args
        review=ReplicaReceipts(ctx,census,boots,trace['ingress'])
        boots[1]='other-service'
        next(r for r in trace['reserve'] if r['engine']==1)['boot']=boots[1]
        with self.assertRaisesRegex(ValueError,'STALE_reserve'):
            review.accept('reserve',trace['reserve'])

    def test_identity_must_be_complete_before_reservation(self):
        for change in ('foreign','duplicate_boot','missing_worker','tp_bool','invalid_async'):
            (ctx,census,boots,trace),_=evidence(V)
            if change=='foreign':
                census['run']='wrong'
            elif change=='duplicate_boot':
                boots[1]=boots[0]
            elif change=='missing_worker':
                census['boots'].pop(1)
            elif change=='tp_bool':
                census['tp'][0]=(False,*census['tp'][0][1:])
            else:
                census['async_scheduling']=1
            with self.assertRaises(ValueError):
                ReplicaReceipts(ctx,census,boots,trace['ingress'])

    def test_boolean_is_not_a_rank(self):
        for field in ('tp','ep'):
            review,t=self.start(V)
            event=next(r for r in t['reserve'] if r['engine']==0)
            event[field]=tuple(False if i==0 else i for i in event[field])
            with self.assertRaisesRegex(ValueError,'STALE_reserve'):
                review.accept('reserve',t['reserve'])

class NativePair(TestCase):
    def replay_until(self, stage, tp=Q):
        from dcatpfi_tools.service_replica_checks import NativeReceipts
        (ctx, census, boots, trace), options = evidence(tp)
        client = options['client']
        review = NativeReceipts(ctx, census, boots, trace['ingress'], client)
        for phase in ('reserve', 'drained', 'applied', 'release_ready', 'resume'):
            broadcast = client.get(phase)
            if phase == stage:
                return review, trace[phase], broadcast
            review.accept(phase, trace[phase], broadcast=broadcast)
        self.fail(stage)

    def test_late_completion_cannot_recover_a_timeout(self):
        for tp in (Q, V, ((7,), (11,))):
            for stage in ('drained', 'resume'):
                review, pair, broadcast = self.replay_until(stage, tp)
                bad = deepcopy(pair)
                second = next(e for e in bad if e['engine'] == 1)
                self.assertIs(second['paused'], stage == 'drained')
                second['control_sync']['completed'] = False
                with self.assertRaisesRegex(ValueError, 'DP_COMPLETION'):
                    review.accept(stage, bad, broadcast=broadcast)
                self.assertEqual(review.failure, (stage, 'DP_COMPLETION'))
                with self.assertRaisesRegex(ValueError, 'TRANSACTION_CLOSED'):
                    review.accept(stage, pair, broadcast=broadcast)

    def test_preparation_precedes_collective(self):
        for stage, key, value in [('reserve', 'waiting', 1), ('release_ready', 'collectives', 1),
                                  ('release_ready', 'transition_ready', False),
                                  ('release_ready', 'pending_operation', True)]:
            review, pair, _ = self.replay_until(stage)
            pair[1][key] = value
            with self.assertRaisesRegex(ValueError, 'PRE_PAUSE_DRAIN|DP_NOT_PREPARED'):
                review.accept(stage, pair)
            self.assertIsNone(review.next_stage)

    def test_no_snapshot_can_substitute_for_a_paired_receipt(self):
        for field in ('round', 'ticket', 'group', 'previous', 'missing'):
            review, pair, broadcast = self.replay_until('resume')
            event = pair[1]
            if field == 'round':
                event['control_sync']['round'] += 1
            elif field == 'ticket':
                event['ticket'] = event['control_sync']['ticket'] = 'same-owner-new-pause'
            elif field == 'group':
                event['control_sync']['group'] = (1, 0)
            elif field == 'previous':
                broadcast['id'] = 'single-drained'
            else:
                broadcast = None
            with self.assertRaises(ValueError):
                review.accept('resume', pair, broadcast=broadcast)
            self.assertIsNone(review.next_stage)
            self.assertEqual(review.failure[0], 'resume')
