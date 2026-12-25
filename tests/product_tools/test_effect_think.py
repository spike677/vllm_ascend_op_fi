"""CPU-only MRv2 checks for generated reasoning boundaries and native cleanup."""
import unittest

import torch

import test_effect_muse as muse
from test_effect_channels import Tokens, batch, phase
from test_effect_sampling import V2, register
from dcatpfi_tools.effect_channels import Channels, Recipient, Think, WINDOW
from dcatpfi_tools.effect_distribution import Distribution
from dcatpfi_tools.effect_sampling import Sampling


OPEN, CLOSE = '<think>', '</think>'
NAME = 'effect.repeat'


def cuts(tag):
    """Enumerate every partition into one or more decoded pieces."""
    if not tag:
        yield ()
    for n in range(1,len(tag)+1):
        for rest in cuts(tag[n:]):
            yield (tag[:n], *rest)


class ThinkTokens(Tokens):
    def __init__(self, *, full=True, template=True):
        super().__init__()
        pieces = [tag[i:j] for tag in (OPEN,CLOSE) for i in range(len(tag))
                  for j in range(i+1,len(tag)+1) if full or j-i<len(tag)]
        extras = ['\n','甲</think>乙','丙<thi','<tool_call>','</tool_call>','<tool','_call>']
        self.parts = list(dict.fromkeys(['special'+str(i) for i in range(4)] +
                                        self.parts[4:8] + self.parts[18:] + pieces + extras))
        self.ids = {s:i for i,s in enumerate(self.parts)}
        self.chat_template = '<think>\n...\n</think>' if template else ''


def scores(t, n):
    x = torch.zeros(n,len(t.parts))
    x[:,:8] = -30.
    x[:,t.ids['天']] = 3.
    return x


class ThinkChannels(unittest.TestCase):
    def setUp(self):
        self.t = ThinkTokens()
        self.c = Channels(self.t, True)
        self.seq = self.t.seq

    def test_select_by_evidence_and_keep_recipient_priority(self):
        for t in (ThinkTokens(template=False), ThinkTokens(full=False)):
            channels = Channels(t, True)
            self.assertEqual(channels.describe()['source'], 'generated_think_end')
            self.assertTrue(phase(channels,t.seq('<thi','nk>','甲','</','think','>')).can_score)
        mixed = Tokens()
        mixed.parts += [OPEN,CLOSE]
        mixed.ids = {s:i for i,s in enumerate(mixed.parts)}
        legacy = Channels(mixed, True)
        self.assertEqual(legacy.describe()['source'], 'generated_recipient_header')
        self.assertEqual(phase(legacy,mixed.seq('to=self<|message|>',OPEN,CLOSE)).channel,'reasoning')
        self.assertTrue(phase(legacy,mixed.seq('to=user<|message|>',OPEN)).can_score)
        explicit = Channels(mixed, True, templates=(Think,Recipient))
        self.assertTrue(phase(explicit,mixed.seq(OPEN,CLOSE)).can_score)
        self.assertFalse(Channels(self.t, True, templates=(Recipient,)).framed)

    def test_unsupported_or_one_sided_template_fails_closed(self):
        t = ThinkTokens(full=False,template=False)
        for marker in ('',OPEN,CLOSE):
            t.chat_template = marker
            with self.assertRaisesRegex(ValueError,'EFFECT_BODY_UNAVAILABLE'):
                Distribution('MRv2',NAME,'high',t,len(t.parts),[4],scope='body')
        with self.assertRaisesRegex(ValueError,'EFFECT_BODY_UNAVAILABLE'):
            Distribution('MRv1',NAME,'high',self.t,len(self.t.parts),[4],scope='body')

    def test_every_split_and_stream_cut(self):
        for tag in (OPEN,CLOSE):
            for pieces in cuts(tag):
                with self.subTest(tag=tag,pieces=pieces):
                    c = Channels(self.t, True)
                    ids = self.seq(*(pieces if tag==OPEN else (OPEN,)), '甲',
                                   *(pieces if tag==CLOSE else (CLOSE,)))
                    for i in range(len(ids)):
                        before = phase(c,ids[:i])
                        self.assertFalse(before.can_score)
                        self.assertFalse(before.tail)
                    after = phase(c,ids)
                    self.assertEqual((after.channel,after.tail,after.can_score),('body',(),True))
                    self.assertEqual(phase(c,ids+self.seq('乙')).tail,self.seq('乙'))

    def test_truncation_or_orphan_close_never_opens_body(self):
        for pieces in ((), ('甲',), ('</','think','>','乙'), (OPEN,'甲','</thi'),
                       ('ink>','甲',CLOSE,'乙'), (OPEN,OPEN,'甲',CLOSE,'乙'),
                       (OPEN,CLOSE,CLOSE,'甲'), (OPEN,'甲','</','乙','>')):
            row = phase(Channels(self.t,True),self.seq(*pieces))
            self.assertFalse(row.can_score or row.tail,pieces)
        # No valid cursor on this sampler and the opener has fallen out.
        large = self.seq(OPEN)+self.seq('甲')*WINDOW+self.seq(CLOSE,'乙')
        self.assertFalse(phase(self.c,large).can_score)

    def test_cropped_nested_or_tool_payload_cannot_start_a_new_stream(self):
        for opener in (OPEN,'<tool_call>'):
            c = Channels(self.t,True)
            ids = self.seq(opener)+self.seq('甲')*WINDOW+self.seq(OPEN,CLOSE,'乙')
            self.assertFalse(phase(c,ids).can_score)
            self.assertFalse(phase(c,ids,extra=self.seq(OPEN,CLOSE,'丙')).can_score)
            self.assertFalse(phase(c,ids+self.seq(OPEN,CLOSE,'丁')).can_score)
            self.assertFalse(c.memo)

    def test_replay_replaces_earlier_delimiter_with_same_short_suffix(self):
        for n in (14,WINDOW-2):
            ids = self.seq(OPEN,CLOSE)+self.seq('甲')*n
            self.assertTrue(phase(self.c,ids).can_score)
            replay = self.seq(OPEN,'丁')+ids[2:]
            self.assertEqual(phase(self.c,replay).channel,'reasoning')
            self.assertFalse(phase(self.c,replay).can_score)

    def test_shared_close_with_incomplete_utf8_keeps_boundary_guard(self):
        t = self.t
        raw = {t.ids['甲</think>乙']:b'</think>\xe4',t.ids['丁']:b'\xb8\x81'}
        t.decode_single_token_bytes = lambda i: raw.get(i,t.parts[i].encode())
        c = Channels(t,True)
        ids = self.seq(OPEN,'甲</think>乙')
        self.assertFalse(phase(c,ids).can_score)
        self.assertTrue(phase(c,ids+self.seq('丁')).can_score)

    def test_nested_reentry_and_shared_boundary_tokens(self):
        ids = self.seq(OPEN,OPEN,'甲',CLOSE)
        self.assertEqual(phase(self.c,ids).channel,'reasoning')
        ids += self.seq('甲</think>乙','丁')
        self.assertEqual(phase(self.c,ids).tail,self.seq('丁'))
        ids += self.seq('丙<thi')
        self.assertFalse(phase(self.c,ids).can_score)
        ids += self.seq('nk>','甲')
        self.assertEqual(phase(self.c,ids).channel,'reasoning')
        self.assertEqual(phase(self.c,ids+self.seq(CLOSE,'丙')).tail,self.seq('丙'))

    def test_tool_payload_cannot_reauthorize_body(self):
        ids = self.seq(OPEN,CLOSE,'甲','<tool')
        self.assertFalse(phase(self.c,ids).can_score)
        ids += self.seq('_call>','甲')
        self.assertEqual(phase(self.c,ids).channel,'tool')
        ids += self.seq(OPEN,'甲',CLOSE,'乙')
        self.assertFalse(phase(self.c,ids).can_score)
        self.assertFalse(phase(self.c,ids+self.seq('</tool_call>','丁')).can_score)

    def test_rolling_reasoning_body_replay_gap_and_slot_lifetime(self):
        ids = self.seq(OPEN)
        for _ in range(2*WINDOW):
            self.assertEqual(phase(self.c,ids).channel,'reasoning')
            ids += self.seq('甲')
        ids += self.seq('</th','ink','>')
        for i in range(2*WINDOW):
            row = phase(self.c,ids)
            self.assertTrue(row.can_score)
            self.assertEqual(row.tail,self.seq('乙')*min(WINDOW,i))
            self.assertEqual(row,phase(self.c,ids))
            ids += self.seq('乙')
        self.assertFalse(phase(self.c,ids,key='new').can_score)
        self.assertFalse(phase(self.c,ids,pos=9).can_score)
        self.c.forget(2)
        self.assertFalse(phase(self.c,ids).can_score)
        phase(self.c,self.seq(OPEN,CLOSE))
        self.assertFalse(phase(self.c,ids).can_score)

    def test_conditioned_prefix_uses_only_committed_anchor(self):
        ids = self.seq(OPEN,'甲','</th')
        anchor = phase(self.c,ids)
        memo = self.c.memo.copy()
        extra = self.seq('ink','>','乙')
        self.assertEqual(phase(self.c,ids,extra=extra).tail,self.seq('乙'))
        self.assertFalse(phase(self.c,ids,extra=extra+self.seq('<thi')).can_score)
        self.assertEqual(self.c.memo,memo)
        self.assertEqual(phase(self.c,ids),anchor)
        self.assertFalse(phase(self.c,ids+self.seq('丙')).can_score)
        self.assertTrue(phase(self.c,ids+extra).can_score)
        self.assertFalse(phase(self.c,ids+extra,extra=self.seq(OPEN)).can_score)
        self.assertTrue(phase(self.c,ids+extra+self.seq('丁')).can_score)

    def test_script_gate_uses_only_complete_body_tokens(self):
        c = Channels(self.t,True,'kana')
        ids = self.seq(OPEN,*'春天早晨','甲</think>乙',*'春天早')
        self.assertFalse(phase(c,ids).can_score)
        self.assertTrue(phase(c,ids+self.seq('晨')).can_score)
        self.assertFalse(phase(c,ids+self.seq('晨','x')).can_score)

    def test_marker_ids_stops_and_native_masks(self):
        t = self.t
        d = Distribution('MRv2',NAME,'high',t,len(t.parts),[4],scope='body')
        ids = self.seq(OPEN,'甲',CLOSE,'乙')
        row = phase(d.channels,ids)
        markers = self.seq(OPEN,CLOSE,'<thi','</','甲</think>乙','丙<thi')
        self.assertTrue(set(markers).issubset(d.protocol_ids))
        self.assertTrue(set(markers).isdisjoint(d.usable))
        x = scores(t,len(markers)+2)
        for i,token in enumerate((*markers,t.eos_token_id)):
            x[i,token] = 3.
        x[-1,t.ids['甲']] = -torch.inf
        orig = x.clone()
        y,n,_ = d.apply(x,[row]*len(x))
        self.assertEqual(n,1)
        self.assertTrue(torch.equal(x,orig) and torch.equal(y[:-1],x[:-1]))
        self.assertTrue(torch.isneginf(y[-1,t.ids['甲']]))
        self.assertTrue(torch.equal(y[:,list(markers)],x[:,list(markers)]))
        self.assertGreater(y[-1,t.ids['乙']],x[-1,t.ids['乙']])


class ThinkSampling(unittest.TestCase):
    def test_prefilled_opener_and_closed_prompt_in_same_ordinary_batch(self):
        t = ThinkTokens()
        r = V2()
        state = r.sampler.req_states
        # Both prompts are two tokens. Only the generated close on slot 2
        # can authorize scoring. A pair in the prompt on slot 0 cannot.
        state.all_token_ids.gpu[2,:5] = torch.tensor(t.seq(OPEN,'\n','甲',CLOSE,'乙'))
        state.all_token_ids.gpu[0,:3] = torch.tensor(t.seq(OPEN,CLOSE,'乙'))
        state.prefill_len.gpu[2] = 2
        h = Sampling(r,t,len(t.parts),[4],42,NAME,'high',scope='body')
        h.attach()
        self.addCleanup(h.detach)
        register(r)
        x = scores(t,2)
        for generated in range(4):
            state.total_len.gpu[2] = 2+generated
            r.batch.p[0] = 1+generated
            r.sample(x.clone(),r.batch)
            self.assertIsNone(h.reason)
            self.assertTrue(torch.equal(r.sampler.seen[1],x[1]))
            self.assertEqual(torch.equal(r.sampler.seen[0],x[0]),generated<3)
        self.assertEqual(h.counts['prefix_reasoning'],2)
        self.assertEqual(h.counts['prefix_body'],2)
        self.assertEqual(h.counts['body_prefix_changed'],1)
        self.assertEqual(h.counts['prefix_unknown'],4)
        self.assertNotIn(OPEN,repr(h.algorithm.channels.memo))

    def test_dflash_acceptance_and_rejection_account_only_returned_rows(self):
        t = ThinkTokens()
        ids = t.seq(OPEN,'甲','</')
        drafts = t.seq('th','ink','>','乙','丙')
        for accepted in (0,2,4,5):
            r = batch(t,ids,accepted,drafts)
            # This double normally returns one constant draft ID. Echo the
            # actual accepted tokens so the real prefix checks still apply.
            native = r.sample
            def sample(hidden_states,input_batch,grammar_output=None):
                result = native(hidden_states,input_batch,grammar_output)
                result[0].sampled_token_ids[0,:accepted] = torch.tensor(drafts[:accepted])
                return result
            r.sample = sample
            h = Sampling(r,t,len(t.parts),[4],42,NAME,'high',spec=muse.SPEC,scope='body')
            h.attach()
            try:
                register(r)
                x = scores(t,7)
                r.sample(x.clone(),r.batch)
                self.assertIsNone(h.reason)
                self.assertTrue(torch.equal(r.sampler.seen[:4],x[:4]))
                self.assertFalse(torch.equal(r.sampler.seen[4:],x[4:6]))
                changed = max(0,accepted-3)
                self.assertEqual(h.counts['body_prefix_changed'],changed)
                self.assertEqual(h.counts['unreturned_changed'],2-changed)
                point, = h.positions.report()['requests'].values()
                self.assertEqual(point['channels']['body'],max(0,accepted-2))
                self.assertEqual(point['changed'],changed)
                if not accepted:
                    state = r.sampler.req_states
                    state.all_token_ids.gpu[2,5] = t.ids['丁']
                    state.total_len.gpu[2] += 1
                    r.pos += 1
                    r.sample(x.clone(),r.batch)
                    self.assertIsNone(h.reason)
                    self.assertTrue(torch.equal(r.sampler.seen[0],x[0]))
                    self.assertEqual(h.counts['changed'],0)
            finally:
                h.detach()
            self.assertIs(r.sample,sample)
            self.assertFalse(h.hooks or h.algorithm.channels.memo)

    def test_scope_switch_and_restore_via_controls(self):
        t = ThinkTokens()
        case = muse.Muse()
        self.addCleanup(case.doCleanups)
        c = case.controls()
        for w in c.native.workers:
            w.model_runner = batch(t,t.seq(OPEN,'甲'))
            w.vllm_config.model_config.get_vocab_size = lambda: len(t.parts)
        for scope in ('body','generation','body'):
            c.declare(effects={NAME:dict(scope=scope)})
            start = c.run_cli('inject '+NAME)
            hooks = []
            for w in c.native.workers:
                r = w.model_runner
                h = w._dcat_effect_state.hook
                hooks.append(h)
                self.assertFalse(h.algorithm.channels.memo)
                register(r)
                x = scores(t,7)
                r.sample(x.clone(),r.batch)
                self.assertEqual(torch.equal(r.sampler.seen[0],x[0]),scope=='body')
            status = c.run_cli('status',NAME,registry=True)
            for report in status['workers']:
                self.assertEqual(report['sampling']['channel_policy']['source'],
                                 'generated_think_end' if scope=='body' else 'unavailable')
                self.assertEqual(report['counters'].get('changed',0),int(scope=='generation'))
            c.declare(effects={NAME:dict(scope='generation' if scope=='body' else 'body')})
            self.assertEqual(c.run_cli('enable',NAME,registry=True,code=4)['reason'],'EFFECT_BUSY')
            done = c.run_cli('clean '+NAME)
            self.assertTrue(done['all_stopped'])
            self.assertEqual(done['generation'],start['generation'])
            self.assertEqual(done['phase'],'clean')
            for h in hooks:
                self.assertFalse(h.hooks or h.algorithm.channels.memo)
                self.assertTrue(all(method.original() for method,_ in h.methods))
