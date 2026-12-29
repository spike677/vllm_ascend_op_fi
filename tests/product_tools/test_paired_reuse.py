"""Small counterexamples. The pinned archives are tested by the CLI, not fixtures."""
import unittest

from tools.service_validation.paired_reuse import CONTROL_INPUT, control_pair, paired_decode, released


def route_pair():
    sample = dict(input_sha256='prompt', index=0, tokens=[31, 32],
                  response=dict(usage=dict(prompt_tokens=2, prompt_tokens_details=dict(cached_tokens=0))))
    def step(request, operand, ids, number):
        n = 2 if number == 1 else 1
        group = []
        for engine in range(2):
            row = dict(run='r', rank=engine, boot='b'+str(engine), tp=[engine], column=[0,1],
                       ep=[0,1], layer=0, branch='AllGather', valid_by_engine=[0,n], valid_rows=n,
                       extent=n, step=number, score_rows=['padding']*n + ['score']*n, before_scores='base',
                       selector_input=operand, selected_weights=operand, ids=[[0,1]]*n + [ids]*n,
                       source=[[request,0,i+2*(number-1),'score'] for i in range(n)] if engine else [None])
            group.append(row)
        return group
    events = [[step('a','base',[2,3],1),step('a','base',[6,7],2)],
              [step('b','rounded',[3,5],1),step('b','rounded',[7,6],2)]]
    base = dict(comparable=True, membership=2, order_only=0, unchanged=0, membership_observed=True,
                weights_differ=True, examples=[dict(position=i,lost=[2],gained=[5]) for i in range(2)],
                order_examples=[])
    return [sample,dict(sample)], events, base


class TestHistoricalComparison(unittest.TestCase):
    def test_decode_permutation(self):
        result = paired_decode(*route_pair())
        self.assertEqual(result['decode'][0]['order_only'], 1)
        self.assertEqual(result['decode'][0]['membership'], 0)
        self.assertFalse(result['off_control'] or result['output_attribution'])

    def test_stop_after_prefix_change(self):
        samples, events, base = route_pair()
        samples[1]['tokens'] = [99,32]
        result = paired_decode(samples,events,base)
        self.assertEqual((result['decode'],result['blocked']), ([], 'PREFIX_DIVERGED'))

    def test_cross_request_and_new_boot(self):
        for field in ('position','request','boot'):
            with self.subTest(field=field):
                samples, events, base = route_pair()
                src = events[1][1][1]
                if field == 'position':
                    src['source'][0][2] += 1
                elif field == 'request':
                    src['source'][0][0] = 'other'
                else:
                    src['boot'] = 'other'
                with self.assertRaisesRegex(ValueError,'DECODE_(DOMAIN|SOURCE)'):
                    paired_decode(samples,events,base)

    def test_decode_other_score(self):
        samples,events,base = route_pair()
        for worker in events[1][1]:
            worker['before_scores'] = 'other'
        result = paired_decode(samples,events,base)
        self.assertEqual((result['decode'],result['blocked']), ([], 'GATE'))

    def test_same_prompt_different_prefix(self):
        response = dict(prompt_token_ids=[4]*28, choices=[{}])
        left = dict(index=4,input_sha256=CONTROL_INPUT,tokens=[1,2,3],response=response)
        right = dict(left,tokens=[1,5,6])
        row, = control_pair([left],[right],False)
        self.assertEqual(row['first'],1)
        self.assertTrue(all('excluded' in item for item in row['history_only']))
        with self.assertRaisesRegex(ValueError,'PROMPT_DRIFT'):
            control_pair([left],[dict(right,input_sha256='other')],False)

    def test_missing_peer_and_undo(self):
        workers = [dict(rank=i, boot=str(i), ok=True, service='r', owner='o', generation=3,
                        binding_verified=True) for i in (7,3)]
        start = dict(active_key=dict(key=['r','o',3,'n']), ranks=workers)
        close = dict(recovery_proven=True, active_key=None, ranks=[
            dict(w, bytes_verified=True, restored=True, synchronized=True, idle_audit=True,
                 bindings=0, hooks=0, owners=0, leases=0) for w in workers])
        idle = dict(active_key=None, service='r', inflight=0, identity=workers, ranks=[
            dict(ok=True, rank=w['rank'], value=dict(owner=None, report=dict(idle=True,pins=0)))
            for w in workers])
        self.assertEqual(released(start,close,idle), ['7','3'])
        with self.assertRaises(ValueError):
            released(start,close,dict(idle,ranks=idle['ranks'][:1]))
        close['ranks'][1]['bytes_verified'] = False
        with self.assertRaisesRegex(ValueError,'SERVICE_UNDO'):
            released(start,close,idle)
