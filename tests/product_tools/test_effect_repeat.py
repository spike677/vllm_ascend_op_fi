"""CPU regressions for repeat candidates, native guards and parser boundaries."""
import unittest
from dataclasses import replace

import torch

from test_effect_channels import Tokens, phase
from test_effect_linear import Linear
from test_effect_sampling import register
from test_effect_think import ThinkTokens
from dcatpfi_tools.effect_channels import Channels, WINDOW
from dcatpfi_tools.effect_distribution import Distribution, FINITE, Row, _repeat
from dcatpfi_tools.effect_sampling import Sampling


NAME = 'effect.repeat'


def extend(tokens, *pieces):
    tokens.parts = list(dict.fromkeys([*tokens.parts,*pieces]))
    tokens.ids = {s:i for i,s in enumerate(tokens.parts)}
    return tokens


def repeat(t, kind='MRv2', level='high', scope='generation'):
    return Distribution(kind,NAME,level,t,len(t.parts),[t.eos_token_id],scope=scope)


def logits(t, rows=1):
    x = torch.full((rows,len(t.parts)),-30.)
    x[:,t.ids['天']] = 0.
    return x


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.t = Tokens()
        self.seq = self.t.seq
        self.row = Row('req',7,23,self.seq(*'甲乙丙丁'))

    def test_unique_starts_match_priority_and_recent_segment_only(self):
        self.assertEqual(_repeat(()),())
        self.assertEqual(_repeat(self.seq('甲')),self.seq('甲'))
        self.assertEqual(set(_repeat(self.seq(*'春甲乙丙丁'))),set(self.seq(*'甲乙丙丁')))
        self.assertEqual(len(_repeat(self.seq(*'甲乙甲丁'))),3)
        # The longer previous context wins over a more recent one-token match.
        self.assertEqual(_repeat(self.seq(*'甲乙丙春乙丁甲乙')),self.seq('丙'))
        d = repeat(self.t)
        for boundary in ('<|eom|>','<stop>','<eos>'):
            row = replace(self.row,tail=self.seq('甲',boundary,'乙','丙'))
            self.assertEqual(set(d._continuation(row)),set(self.seq('乙','丙')))
        row = replace(self.row,reserved=self.seq('丙'))
        self.assertEqual(d._continuation(row),self.seq('丁'))
        self.assertFalse(d._continuation(replace(row,reserved=self.seq('丁'))))

    def test_single_legal_winner_and_device_ties(self):
        t = self.t
        for kind in ('MRv1','MRv2'):
            d = repeat(t,kind)
            x = logits(t,5)
            x[:,list(self.row.tail)] = -2.
            x[1:,t.ids['甲']] = -1.
            x[2:,t.ids['甲']] = -torch.inf
            x[2:,t.ids['乙']] = -1.
            x[3:,list(self.row.tail)] = -torch.inf
            x[4,t.ids['丁']] = -2.
            before = x.clone()
            rng = torch.random.get_rng_state()
            marks = {}
            y,n,m = d.apply(x,[self.row]*len(x),detail=marks)
            self.assertEqual((n,m),(4,4))
            winners = ['丁' if kind=='MRv1' else '丙','甲','乙',None,'丁']
            for i,word in enumerate(winners):
                actual = torch.where(y[i]!=x[i])[0].tolist()
                self.assertEqual(actual,[] if word is None else [t.ids[word]])
                if kind=='MRv2' and word is not None:
                    self.assertEqual(marks[i][7:],actual)
            self.assertTrue(torch.equal(x,before))
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertTrue(torch.equal(y,d.apply(x.flip(0),[self.row]*len(x))[0].flip(0)))

    def test_dtype_caps_and_hard_gap(self):
        t = self.t
        for dtype in (torch.float32,torch.bfloat16,torch.float16):
            for level,limit in [('low',2.),('medium',5.5),('high',32.)]:
                d = repeat(t,level=level)
                self.assertEqual(d.cap,limit)
                x = logits(t,5).to(dtype)
                x[:,t.ids['乙']] = torch.tensor([-1.,-5.,-10.,-12.,-36.])
                x[-1,list(self.row.tail)] = -36.
                y,n,m = d.apply(x,[self.row]*len(x))
                self.assertEqual((n,m),(5,5))
                self.assertLessEqual((y.float()-x.float()).abs().max().item(),limit)
                self.assertEqual(y[-1].argmax().item(),t.ids['天'])
                for gap_row in (2,3):
                    self.assertEqual(y[gap_row].argmax().item(),t.ids['乙' if level=='high' else '天'])

    def test_stops_protocol_sentinels_and_negative_infinity(self):
        t = self.t
        d = repeat(t)
        x = logits(t,8)
        x[:,t.ids['甲']] = -1.
        x[0,t.eos_token_id] = -.5
        x[1,t.ids['<stop>']] = -.1
        x[2,t.ids['<|message|>']] = 0.
        x[3,t.ids['乙']] = torch.nan
        x[4,t.ids['乙']] = torch.inf
        x[5,t.ids['乙']] = 1.e8
        x[6,list(self.row.tail)] = -torch.inf
        row = replace(self.row,reserved=t.seq('<stop>'),termination=t.seq('<eos>','<stop>'))
        y,n,m = d.apply(x,[row]*7+[replace(row,can_score=False)])
        self.assertEqual((n,m),(0,0))
        torch.testing.assert_close(x,y,equal_nan=True)

    def test_incomplete_byte_and_punctuation_boundaries(self):
        t = extend(self.t,'\ufffd','','，','\n')
        d = repeat(t)
        for fragment in ('\ufffd',''):
            row = replace(self.row,tail=t.seq('甲','乙',fragment))
            self.assertFalse(d._continuation(row))
            self.assertEqual(d._continuation(replace(row,tail=row.tail+t.seq('丁'))),t.seq('丁'))
        for symbol in ('，','\n'):
            self.assertEqual(d._continuation(replace(self.row,tail=t.seq('甲','乙',symbol))),
                             t.seq(symbol))
        # The byte reader, when present, overrides a permissive text decoder.
        t.decode_single_token_bytes = lambda _: b'\xe4'
        self.assertEqual(repeat(t).apply(logits(t),[self.row])[1:],(0,0))

    def test_short_and_long_greedy_cycles_from_unmatched_history(self):
        t = self.t
        for length,period in ((128,2),(256,3),(1024,4)):
            d = repeat(t,scope='body')
            phrase = self.row.tail[-period:]
            ids = t.seq('to=self<|message|>','春','<|eom|>','to=user<|message|>') + phrase
            x = logits(t)
            x[:,list(phrase)] = -7.
            x[:,phrase[0]] = -6.
            for i in range(length-len(phrase)):
                row = phase(d.channels,ids)
                self.assertTrue(row.can_score)
                self.assertLessEqual(len(row.tail),WINDOW)
                y,n,m = d.apply(x,[row])
                self.assertEqual((n,m),(1,1))
                token = int(y.argmax())
                self.assertEqual(token,phrase[i%period])
                ids += (token,)
            x[0,t.eos_token_id] = 1.
            self.assertEqual(d.apply(x,[phase(d.channels,ids)])[1:],(0,0))


class ParserBoundaryTests(unittest.TestCase):
    def test_chatml_implicit_and_explicit_open_require_generated_close(self):
        t = extend(ThinkTokens(),'<|im_start|>','assistant','user','<|im_end|>')
        for role,has_body in [('assistant',True),('user',False)]:
            for explicit in (False,True):
                prompt = t.seq('<|im_start|>',role,'\n')
                ids = t.seq('<think>','甲') if explicit else t.seq('甲')
                c = Channels(t,True)
                cursor = c.begin(0,'req',len(prompt),len(ids),ids,prompt_tail=prompt)
                row = Row('req',len(ids)-1,7,ids)
                self.assertFalse(c.project(row,cursor,len(ids),0).can_score)
                for piece in ('</th','ink'):
                    ids += t.seq(piece)
                    self.assertFalse(phase(c,ids,slot=0,key='req',pos=len(prompt)).can_score)
                ids += t.seq('>','乙')
                scored = phase(c,ids,slot=0,key='req',pos=len(prompt))
                self.assertEqual(scored.can_score,has_body or explicit)
                self.assertEqual(scored.tail,t.seq('乙') if scored.can_score else ())
        self.assertFalse(phase(Channels(t,True),t.seq('甲','</think>','乙')).can_score)

    def test_chatml_turn_end_and_tool_are_not_body(self):
        t = extend(ThinkTokens(),'<|im_start|>','<|im_end|>','<|im_','end|>')
        ids = t.seq('<think>','甲','</think>','乙')
        for boundary in (('<|im_start|>',),('<|im_end|>',),('<|im_','end|>'),('<tool_call>',)):
            c = Channels(t,True)
            self.assertTrue(phase(c,ids).can_score)
            extra = ()
            for part in boundary:
                extra += t.seq(part)
                self.assertFalse(phase(c,ids,extra=extra).can_score)
            self.assertTrue(phase(c,ids).can_score)
            self.assertFalse(phase(c,ids+extra+t.seq('甲')).can_score)
        for token in ('<|im_start|>','<|im_end|>','<|im_'):
            self.assertIn(t.ids[token],c.protocol)

    def test_muse_glimmer_recipient_boundaries_and_atem_handoff(self):
        t = extend(Tokens(),'<atem:', 'invoke', ' name="f">', '<atem:function_calls>')
        c = Channels(t,True)
        ids = t.seq('to=self<|message|>','<atem:function_calls>','甲','<|eom|>')
        self.assertFalse(phase(c,ids).can_score)
        for word in ('to=','user','<|','message'):
            ids += t.seq(word)
            self.assertFalse(phase(c,ids).can_score)
        ids += t.seq('|>','乙')
        self.assertEqual(phase(c,ids).tail,t.seq('乙'))
        self.assertTrue(phase(c,ids+t.seq('丙')).can_score)
        for ending in (('<|eot|>',),('<|eom|>',),('<|start|>',),('to=self<|message|>',),
                       ('to=fn<|message|>',),('<atem:function_calls>',),('<atem:','invoke',' name="f">')):
            self.assertFalse(phase(c,ids,extra=t.seq(*ending,'甲')).can_score,ending)
        self.assertTrue(phase(c,ids).can_score)

    def test_all_seven_effects_leave_reasoning_unchanged(self):
        for t,start,end in [(ThinkTokens(),('<think>',),('</think>',)),
                            (Tokens(),('to=self<|message|>',),('<|eom|>','to=user<|message|>'))]:
            for name in FINITE:
                with self.subTest(name=name,start=start):
                    d = Distribution('MRv2',name,'high',t,len(t.parts),[4],scope='body')
                    ids = t.seq(*start,*'甲乙丙丁春天')
                    reasoning = phase(d.channels,ids)
                    self.assertEqual(reasoning.channel,'reasoning')
                    self.assertFalse(reasoning.can_score or reasoning.tail)
                    x = logits(t)
                    self.assertEqual(d.apply(x,[reasoning])[1:],(0,0))
                    body = phase(d.channels,ids+t.seq(*end,*'春天早晨'))
                    self.assertTrue(body.can_score)
                    self.assertEqual(body.tail,t.seq(*'春天早晨'))


class RepeatSpeculation(unittest.TestCase):
    def test_mtp_and_dflash_use_only_this_conditional_prefix(self):
        for method,n,prompt_len in [('mtp',3,128),('dflash',5,256)]:
            for accepted in (0,n):
                with self.subTest(method=method,accepted=accepted):
                    self.exercise(method,n,prompt_len,accepted)

    def exercise(self,method,n,prompt_len,accepted):
        # Use an actual request-state tensor with a repeated prompt. Only
        # the four committed body tokens can seed a cycle in the first row.
        t = ThinkTokens() if method=='mtp' else Tokens()
        header = ('<think>','春','</think>') if method=='mtp' else (
            'to=self<|message|>','春','<|eom|>','to=user<|message|>')
        phrase = t.seq(*'甲乙丙丁')
        ids = t.seq(*header)+phrase
        runner = Linear(method,n,accepted=accepted,local=[2])
        runner.tokenizer = t
        state = runner.sampler.req_states
        stop = prompt_len+len(ids)
        state.prompt_len.gpu[2] = state.prefill_len.gpu[2] = prompt_len
        state.total_len.gpu[2] = stop
        state.all_token_ids.gpu = torch.full((3,stop+n+8),t.ids['春'])
        state.all_token_ids.gpu[2,prompt_len:stop] = torch.tensor(ids)
        runner.pos_axis = torch.arange(stop-1,stop+n)
        runner.drafts = torch.tensor((ids[-1],*(phrase*2)[:n]))
        runner.speculator.draft_logits = torch.zeros(3,n,len(t.parts))
        # Echo the accepted draft prefix, replacing the fixture's constant IDs.
        native = runner.sample
        def sample(hidden_states,input_batch,grammar_output=None):
            result = native(hidden_states,input_batch,grammar_output)
            result[0].sampled_token_ids[0,:accepted] = runner.drafts[1:accepted+1]
            return result
        runner.sample = sample
        h = Sampling(runner,t,len(t.parts),[4],42,NAME,'high',spec=runner.spec,scope='body')
        h.attach()
        try:
            register(runner)
            x = logits(t,n+2)
            x[:,list(phrase)] = torch.tensor([-4.,-5.,-6.,-7.])
            x[:,t.ids['春']] = -1.
            runner.sample(x.clone(),runner.batch)
            self.assertIsNone(h.reason)
            self.assertEqual(runner.sampler.seen.argmax(-1).tolist(),list((phrase*2)[:n+1]))
            self.assertEqual(h.counts['body_prefix_changed'],accepted+1)
            self.assertEqual(h.counts['unreturned_changed'],n-accepted)
            self.assertEqual(h.counts['accepted_drafts'],accepted)
            self.assertFalse(runner.speculator.draft_logits.any())
            if not accepted:
                state.all_token_ids.gpu[2,stop] = t.ids['春']
                state.total_len.gpu[2] += 1
                runner.pos_axis += 1
                runner.drafts[0] = t.ids['春']
                runner.sample(x.clone(),runner.batch)
                self.assertIsNone(h.reason)
                self.assertEqual(runner.sampler.seen[0].argmax().item(),t.ids['春'])
        finally:
            h.detach()
        self.assertFalse(h.hooks or h.algorithm.channels.memo)
