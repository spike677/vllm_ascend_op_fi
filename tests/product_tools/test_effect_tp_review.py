"""Logical positions count once, including when two samplers receive the same row."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase

from tools.service_validation.effect_tp_review import axis_counts, paired_text, public_outcome
from tools.service_validation.effect_questions import QUESTIONS


def state(rank,n,sharded=False):
    return dict(rank=rank,runner='MRv2',engine=0,tp=[0,1],dp=[rank],
                sampling=dict(batch_sharder=sharded,axis_sha256=str(n),max_local_rows=int(n>0)),
                counters=dict(eligible=n,greedy_rows=n,changed=n,changed_scores=n,calls=n))


class TPAccounting(TestCase):
    def test_long_glyph_delivery_uses_checked_sampling_parameters(self):
        from pathlib import Path
        from unittest.mock import patch
        from tools.service_validation import effect_tp_review as tp

        def read(path):
            i=int(path.stem.split('-')[-1])
            size=(5,11,7,13)[i]
            request=tp.glyph_payload('acceptance','long',i)
            if path.stem==drift:
                request['temperature']=.85
            return dict(payload=request,start=1,end=2,response=dict(
                id=path.stem,usage=dict(completion_tokens=size),
                choices=[dict(token_ids=[7]*size,text='x',finish_reason='stop')]))

        def replay():
            with patch.object(tp,'read',read):
                return tp._payloads(Path('.'),'long',4,{s:(0,3) for s in tp.STAGES},
                                    set(),'effect.rare_char',True)[1]

        drift=None
        self.assertEqual(replay(),Counter(greedy=12,random=24))
        drift='active-long-0'
        with self.assertRaisesRegex(ValueError,'TP_REQUEST'):
            replay()

    def test_linear_prefix_counts_stop_trimming_and_bad_drafts(self):
        from types import SimpleNamespace as NS
        from test_effect_linear import Linear, activate, scores
        hooks=[]
        for rank in range(2):
            hook=activate(Linear('mtp',1,1,1))
            self.addCleanup(hook.detach)
            for slot in (2,0):
                hook.runner.sampler.add_request(slot,NS(stop_token_ids=[],temperature=0.))
            hooks.append(hook)
        def snapshot():
            return {k:dict(state(k,0),sampling=h.sampling_report(),counters=dict(h.counts))
                    for k,h in enumerate(hooks)}
        base=snapshot()
        for h in hooks:
            h.runner.sample(scores(3),h.runner.batch)
        end=snapshot()
        spec=dict(method='mtp',num_speculative_tokens=1)
        records=[dict(payload=dict(temperature=0.),active=dict(token_ids=[4])) for _ in range(2)]
        def check(rows):
            return axis_counts(base,rows,Counter(greedy=2),spec=spec,records=records)['linear']
        out=check(end)
        self.assertEqual((out['accepted'],out['returned'],out['api_tokens']),(1,3,2))
        self.assertEqual(out['return_excess'],dict(greedy=1,random=0))
        self.assertFalse(out['verified_committed_by_position'])
        for change in (lambda x:x['counters'].update(accepted_drafts=0),
                       lambda x:x['sampling'].update(verification='unverified'),
                       lambda x:x['sampling'].update(draft_steps=5),
                       lambda x:x['sampling']['positions'].update(replayed=1)):
            bad=deepcopy(end)
            for row in bad.values():
                change(row)
            with self.assertRaises(ValueError):
                check(bad)
        records[1]['active']['token_ids']=[1,2,3]
        with self.assertRaisesRegex(ValueError,'TP_RETURN_BOUNDS'):
            check(end)

    def test_stop_and_one_in_flight_call(self):
        from tools.service_validation.effect_tp_review import _return_bounds
        def events(*tail):
            return dict(enumerate([128]+[x|128 for x in tail]))
        a,b,c=24,40,72  # accepted draft, bonus, correction
        prefix=events(a,b)
        successor=events(a,b,a,b)
        _return_bounds([prefix,successor],[3,2],1,2)
        _return_bounds([prefix],[2],1,1)
        for rows,used,depth,code in (
                ([successor],[3],1,'BOUNDS'), ([events(c,c,c)],[2],2,'BOUNDS'),
                ([events(c,c)],[1],2,'BOUNDS'), ([prefix],[4],2,'BOUNDS'),
                ([prefix,successor],[1,1],2,'BOUNDS'),
                ([events(a)],[1],2,'SEQUENCE'), ([events(a,a,b)],[3],2,'SEQUENCE'),
                ([events(b)],[1],2,'SEQUENCE')):
            with self.assertRaisesRegex(ValueError,'TP_(RETURN|DRAFT)_'+code):
                _return_bounds(rows,used,1,depth)
        with self.assertRaisesRegex(ValueError,'TP_ASYNC_DEPTH'):
            _return_bounds([prefix],[2],1,3)

    def test_replicated(self):
        base={k:state(k,1) for k in range(2)}
        end={k:state(k,7) for k in range(2)}
        self.assertEqual(axis_counts(base,end,Counter(greedy=6))['changed'],6)
        for field,where,value in [('axis_sha256','sampling','another-request'),
                                  ('batch_sharder','sampling',True),('eligible','counters',9)]:
            copy=deepcopy(end)
            copy[1][where][field]=value
            with self.assertRaises(ValueError):
                axis_counts(base,copy,Counter(greedy=6))
        with self.assertRaises(ValueError):
            axis_counts(base,end,Counter(greedy=12))
        with self.assertRaises(ValueError):
            axis_counts(base,{0:end[0]},Counter(greedy=6))

    def test_empty_or_asymmetric_shards(self):
        base={k:state(k,0,True) for k in range(2)}
        for n in (0,2):
            end={0:state(0,n,True),1:state(1,6,True)}
            value=axis_counts(base,end,Counter(greedy=n+6))
            self.assertEqual(value['layout'],'sharded')
            self.assertEqual(value['changed'],6+n)
            end[1]['tp']=[1,0]
            with self.assertRaises(ValueError):
                axis_counts(base,end,Counter(greedy=n+6))

    def test_declared_tp4_is_not_four_independent_requests(self):
        members=(3,1,0,2)
        def batch(counts,sharded=False):
            return {r:dict(state(r,n,sharded),tp=list(members),world=list(range(4)),phase='active',
                           generation='current',boot=f'worker-{r}',effect='effect.repeat',level='high',
                           attached=True,sampling_error=None)
                    for r,n in zip(members,counts,strict=True)}
        base=batch([0]*4)
        end=batch([48]*4)
        for row in end.values():
            row['counters'].update(changed=33,unchanged=15)
        counts=Counter(greedy=48)
        summary=axis_counts(base,end,counts,tp=members)
        self.assertEqual((summary['logical_rows'],summary['changed']),(48,33))
        with self.assertRaisesRegex(ValueError,'TP_ROSTER'):
            axis_counts(base,end,counts)
        with self.assertRaisesRegex(ValueError,'TP_LOGICAL_USAGE'):
            axis_counts(base,end,Counter(greedy=192),tp=members)
        for mut in (lambda x:x.pop(0),lambda x:x[1].update(boot='replaced'),
                    lambda x:x[3].update(generation='old'),lambda x:x[2].update(attached=False),
                    lambda x:x[3].update(tp=[0,1,2,3]),lambda x:x[0].update(dp=[0,1]),
                    lambda x:x[0]['sampling'].update(axis_sha256='different'),
                    lambda x:x[2]['counters'].update(unsupported_draft=1)):
            corrupt=deepcopy(end)
            mut(corrupt)
            with self.assertRaises(ValueError):
                axis_counts(base,corrupt,counts,tp=members)
        shards=axis_counts(batch([0]*4,True),batch([9,0,7,3],True),Counter(greedy=19),tp=members)
        self.assertEqual((shards['logical_rows'],shards['layout']),(19,'sharded'))

    def test_public_markers_do_not_leak_hidden_fields_or_infer_sampler_selection(self):
        class Chat(dict):
            def get(self,key,default=None):
                if key!='content':
                    raise AssertionError(key)
                return super().get(key,default)
        first=dict(finish_reason='stop',message=Chat(content='answer',reasoning_content='private'))
        a=public_outcome(first,committed_ids=[5,4])
        b=public_outcome(first,committed_ids=[5,6])
        self.assertEqual(a['answer_sha256'],b['answer_sha256'])
        self.assertNotEqual(a['committed_sha256'],b['committed_sha256'])
        self.assertFalse({'content','text','reasoning','reasoning_content','committed_ids'} & set(a))
        self.assertNotIn('private',repr(a))
        x=public_outcome(dict(message=Chat(content=None),text='ignored',finish_reason='length'))
        self.assertFalse(x['nonempty'])
        self.assertIsNone(x['committed_count'])
        self.assertEqual(x['channel'],'message.content')
        self.assertEqual(public_outcome({'text':'answer'})['answer_sha256'],a['answer_sha256'])
        with self.assertRaisesRegex(ValueError,'TP_COMMITTED_IDS'):
            public_outcome(first,committed_ids=[5,-1])

    def test_text_keeps_unparsed_and_repeated_prompts_separate(self):
        def request(temperature,text):
            p=dict(prompt=QUESTIONS[0][1],temperature=temperature)
            baseline=dict(text=' 13',token_ids=[1],finish='stop')
            active=dict(text=text,token_ids=[2,2],finish='length')
            return dict(payload=p,baseline=baseline,after=baseline,active=active)
        name='effect.output_degrade'
        runs=[dict(name=name,pool_details={},records=[request(0,' 14'),request(.85,'$13$')])]
        info=paired_text(runs)[name]
        self.assertEqual((info['prompts'],info['paired']),(1,2))
        self.assertEqual(info['first_answer']['baseline']['correct'],2)
        self.assertEqual(info['first_answer']['active']['parsed'],1)
        self.assertEqual(info['all']['active']['finish'],{'length':2})
        self.assertEqual(info['random']['active']['adjacent'],1)
        self.assertEqual(info['greedy']['after']['same_as_baseline'],1)
