"""Default scope, prefill trust and global committed history on CPU."""
from types import SimpleNamespace as NS
import json
import unittest

import torch

import test_effect_client as rpc
import test_effect_muse as muse
from test_effect_sampling import V1, V2, register, Tokenizer, W, scores as basic
from test_effect_channels import Tokens, batch
from test_effect_think import ThinkTokens, scores
from test_effect_repeat import extend
from dcatpfi_tools.effect_channels import Channels, Think, PairedTag, WINDOW
from dcatpfi_tools.effect_distribution import Distribution, Row, FINITE, NAN
from dcatpfi_tools.effect_sampling import Sampling
from dcatpfi_tools.effects.runtime import reasoning_metadata
from tools.service_validation.effect_receipts import cycle

NAME = 'effect.repeat'
HEAD = ('<|im_start|>','assistant','\n')
EMPTY = (*HEAD,'<think>','</think>')


def tokenizer():
    return extend(ThinkTokens(),*HEAD,'user','<|im_end|>','<analysis>','</analysis>')


def feed(r, t, slot, prompt, output=(), prefill=None):
    state=r.sampler.req_states
    ids=prompt+output
    state.all_token_ids.gpu[slot,:len(ids)]=torch.tensor(ids)
    state.prompt_len.gpu[slot]=len(prompt)
    state.prefill_len.gpu[slot]=len(prompt) if prefill is None else prefill
    state.total_len.gpu[slot]=len(ids)
    if hasattr(r.batch,'p'):
        r.batch.p[r.batch.idx_mapping_np.index(slot)]=len(ids)-1


class Defaults(unittest.TestCase):
    def setUp(self):
        self.c = rpc.Control()
        self.addCleanup(self.c.doCleanups)
        self.c.setUp()

    def test_defaults_and_legacy_generation_cleanup(self):
        c=self.c
        c.declare(effects={NAME:{'level':'medium'}})
        self.assertEqual(c.run_cli('list')['scopes'][NAME],'auto')
        for name in FINITE:
            self.assertEqual(c.run_cli('show',name,registry=True)['scopes'][name],'auto')
        self.assertEqual(c.run_cli('show',NAN,registry=True)['scopes'][NAN],'generation')
        c.declare(effects={NAME:{'scope':'generation'}})
        start=c.run_cli('inject '+NAME)
        self.assertNotIn('scope',start)
        self.assertNotIn('scope',c.native.calls[-1])
        with rpc.client._receipt(dict(model='model',port=1234)) as path:
            self.assertNotIn('scope',json.loads(path.read_text())['key'])
        c.declare()
        self.assertTrue(c.run_cli('query '+NAME)['same_operation'])
        self.assertTrue(c.run_cli('clean '+NAME)['all_stopped'])
        self.assertNotIn('scope',c.native.calls[-1])
        self.assertEqual(c.run_cli('inject '+NAME)['scope'],'auto')
        self.assertTrue(c.run_cli('clean '+NAME)['all_stopped'])

    def test_mrv1_and_plain_mrv2_fall_back_to_generation(self):
        for r in (V1(),V2()):
            h=Sampling(r,Tokenizer(),W,[7],42,NAME,'high',scope='auto')
            h.attach()
            try:
                self.assertFalse(h.algorithm.channels.framed)
                if h.target:
                    register(r)
                    r.sample(basic(),r.batch)
                else:
                    r._sample(basic())
                self.assertIsNone(h.reason)
                self.assertGreater(h.counts['changed'],0)
            finally:
                h.detach()

    def test_auto_receipts_and_natural_config_take_priority(self):
        c=self.c
        tok=extend(Tokens(),'<think>','</think>','<analysis>','</analysis>')
        meta=NS(reasoning_parser='muse_glimmer',reasoning_start_token_ids=tok.seq('<analysis>'),
                natural_reasoning_end_token_ids=tok.seq('</analysis>'),
                reasoning_end_token_ids=tok.seq('甲','</analysis>'))
        for w in c.native.workers:
            w.model_runner=V2()
            w.model_runner.tokenizer=tok
            w.vllm_config.reasoning_config=meta
            w.vllm_config.model_config.get_vocab_size=lambda:len(tok.parts)
        with self.assertLogs('vllm.dcat.effects',level='INFO') as logs:
            start=c.run_cli('inject '+NAME)
            for w in c.native.workers:
                h=w._dcat_effect_state.hook
                self.assertEqual(h.algorithm.channels.policy.required,('<analysis>','</analysis>'))
                r=w.model_runner
                register(r)
                feed(r,tok,2,tok.seq('<analysis>'),tok.seq('甲','</analysis>','乙'))
                r.sample(scores(tok,2),r.batch)
                self.assertEqual(h.counts['body_prefix_changed'],1)
            controls=[start,c.run_cli('query '+NAME),c.run_cli('clean '+NAME),c.run_cli('query '+NAME)]
        self.assertEqual(cycle(controls,logs.output,c.native.groups,'model')['scope'],'auto')
        controls[-1].pop('scope')
        with self.assertRaisesRegex(ValueError,'CHECK_SCOPE'):
            cycle(controls,logs.output,c.native.groups,'model')

    def test_coexisting_protocols(self):
        self.assertIs(Think,PairedTag)
        t=extend(Tokens(),'<think>','</think>')
        for parser,expected in [('muse_glimmer','generated_recipient_header'),
                                ('qwen4','generated_think_end'),('','generated_recipient_header')]:
            cfg=NS(structured_outputs_config=NS(reasoning_parser=parser))
            d=Distribution('MRv2',NAME,'high',t,len(t.parts),[4],scope='auto',
                           reasoning=reasoning_metadata(cfg,t))
            self.assertEqual(d.channels.describe()['source'],expected)

class PromptBoundary(unittest.TestCase):
    def setUp(self):
        self.t=tokenizer()
        self.r=V2()
        self.r.sampler.req_states.all_token_ids.gpu=torch.zeros(3,300,dtype=torch.long)

    def attach(self,scope='auto',name=NAME):
        t=self.t
        h=Sampling(self.r,t,len(t.parts),[4],42,name,'high',scope=scope)
        h.attach()
        self.addCleanup(h.detach)
        register(self.r)
        return h

    def test_plain_completions_and_protected_chat_share_a_batch(self):
        r,t=self.r,self.t
        plain=t.seq('甲')*128
        chat=t.seq(*HEAD,'<think>')
        h=self.attach()
        x=scores(t,2)
        for length in (0,1,16,36,62,88,117,132):
            output=t.seq('乙')*length
            feed(r,t,2,plain,output)
            feed(r,t,0,chat,output)
            r.sample(x.clone(),r.batch)
            self.assertIsNone(h.reason)
            self.assertEqual(torch.equal(r.sampler.seen[0],x[0]),not length)
            self.assertTrue(torch.equal(r.sampler.seen[1],x[1]))
        self.assertEqual(h.counts['prefix_reasoning'],8)
        self.assertEqual(h.counts['prefix_unknown'],8)
        # An unobserved stretch of a native completion needs no body proof.
        feed(r,t,2,plain,t.seq('乙')*170)
        r.sample(x.clone(),r.batch)
        self.assertFalse(torch.equal(r.sampler.seen[0],x[0]))

    def test_empty_prefilled_thinking_starts_body_and_survives_first_token(self):
        for scope in ('auto','body'):
            t,r=self.t,self.r
            h=self.attach(scope,'effect.garbled')
            for i,output in enumerate(((),t.seq('甲'))):
                feed(r,t,2,t.seq(*EMPTY),output)
                feed(r,t,0,t.seq(*HEAD,'<think>','\n','\n','</think>','\n'),output)
                x=scores(t,2)
                r.sample(x.clone(),r.batch)
                self.assertIsNone(h.reason)
                self.assertEqual(h.counts['body_prefix_changed'],2*(i+1))
                self.assertTrue(all(entry[-1].first==0 for entry in h.algorithm.channels.committed.values()))
            h.detach()
            self.assertFalse(h.algorithm.channels.committed)

    def test_history_or_orphan_never_grants_body(self):
        t=self.t
        for scope in ('body','auto'):
            for prompt in [('</think>',),('<think>','</think>'),(*HEAD,'<think>','甲','</think>'),
                           (*EMPTY,'<|im_end|>','<|im_start|>','user','甲'),
                           (*EMPTY,'<|im_end|>',*HEAD),(*EMPTY,'<tool_call>'),
                           ('<|im_start|>','user','<think>','</think>')]:
                c=Channels(t,True,auto=scope=='auto')
                ids=t.seq(*prompt)
                cursor=c.begin(0,'a',len(ids),0,(),prompt_tail=ids)
                self.assertFalse(c.project(Row('a',0,1,()),cursor,0,0).can_score,prompt)
                self.assertFalse(c.project(Row('a',1,1,t.seq('甲')),cursor,1,1).can_score,prompt)
            c=Channels(t,True,auto=scope=='auto')
            ids=t.seq(*EMPTY)
            self.assertTrue(c.project(Row('a',0,1,()),c.begin(2,'a',len(ids),0,(),prompt_tail=ids),0,0).can_score)
            cursor=c.begin(2,'a',len(ids),1,t.seq('乙'))
            self.assertEqual(c.project(Row('a',1,1,t.seq('乙')),cursor,1,0).tail,t.seq('乙'))

    def test_resumed_prefill_is_not_the_real_prompt(self):
        t,r=self.t,self.r
        h=self.attach()
        # Both would end with the same empty block if prefill_len were used.
        feed(r,t,2,t.seq(*EMPTY),t.seq('甲'),len(EMPTY)+1)
        feed(r,t,0,t.seq(*HEAD),t.seq('<think>','</think>','乙'),len(HEAD)+3)
        r.sample(scores(t,2),r.batch)
        self.assertIsNone(h.reason)
        self.assertEqual(h.counts['body_prefix_changed'],1)
        self.assertEqual(h.counts['channel_skipped'],1)

    def test_move_across_slots_and_revalidate_rolled_window(self):
        t,r=self.t,self.r
        h=self.attach('body')
        prompt=t.seq(*HEAD)
        ids=t.seq('<think>','</think>')
        x=scores(t,2)
        for length in (0,20,48,74,100,128):
            feed(r,t,2,prompt,ids+t.seq('甲')*length)
            feed(r,t,0,prompt,t.seq('乙'))
            r.sample(x.clone(),r.batch)
        st=r.sampler.req_states
        st.index_to_req_id={0:'a',2:'b'}
        st.req_id_to_index={'a':0,'b':2}
        r.batch.idx_mapping_np=[0,2]
        r.batch.local=[0,2]
        register(r)
        feed(r,t,0,prompt,ids+t.seq('甲')*129,len(prompt)+131)
        feed(r,t,2,prompt,t.seq('乙'))
        r.sample(x.clone(),r.batch)
        self.assertIsNone(h.reason)
        self.assertFalse(torch.equal(x[0],r.sampler.seen[0]))
        self.assertTrue(torch.equal(x[1],r.sampler.seen[1]))
        # Change the oldest ID of the saved 32, now outside the new 32.
        feed(r,t,0,prompt,ids+t.seq('甲')*130,len(prompt)+131)
        st.all_token_ids.gpu[0,len(prompt)+131-WINDOW]=t.ids['丁']
        r.sample(x.clone(),r.batch)
        self.assertTrue(torch.equal(x[0],r.sampler.seen[0]))
        self.assertNotIn(('a',len(prompt)),h.algorithm.channels.committed)

    def test_tp_idle_then_owner_and_uncommitted_drafts(self):
        for t,head in [(self.t,('<think>','</think>')),(Tokens(),('to=user<|message|>',))]:
            r=batch(t,t.seq(*head),local=())
            h=Sampling(r,t,len(t.parts),[4],42,NAME,'high',spec=muse.SPEC,scope='auto')
            h.attach()
            register(r)
            try:
                for length in (0,24,48,72,96,120,140):
                    ids=t.seq(*head)+t.seq('甲')*length
                    feed(r,t,2,t.seq('甲','乙'),ids)
                    r.pos=len(ids)+1
                    if length==140:
                        r.batch_sharder.local=[2]
                    r.draft=[ids[-1],t.ids['<tool_call>' if t is self.t else '<|eom|>']]+[4]*4
                    r.sample(scores(t,7),r.batch)
                    self.assertIsNone(h.reason)
                self.assertEqual(h.counts['empty_shard'],6)
                self.assertEqual(h.counts['body_prefix_changed'],1)
                self.assertEqual(h.algorithm.channels.committed['a',2][-1].channel,'body')
                feed(r,t,2,t.seq('甲','乙'),ids+t.seq('乙'))
                r.pos+=1
                r.sample(scores(t,7),r.batch)
                self.assertEqual(h.counts['body_prefix_changed'],2)
            finally:
                h.detach()
            self.assertFalse(h.algorithm.channels.committed)

    def test_lru_eviction_reuse_and_gap_fail_closed(self):
        c=Channels(self.t,True,auto=True)
        c.LIMIT=2
        prompt=self.t.seq(*HEAD)
        ids=self.t.seq('<think>','</think>')
        for name in ('a','b','a','c'):
            c.advance(name,len(prompt),prompt,2,ids)
        self.assertEqual(list(c.committed),[('a',len(prompt)),('c',len(prompt))])
        for key in ('b','a'):
            self.assertEqual(c.advance(key,len(prompt),prompt,130,self.t.seq('甲')*64),(None,'unknown'))
        self.assertNotIn('<think>',repr(c.committed))
        self.assertNotIn('assistant',repr(c.committed))
