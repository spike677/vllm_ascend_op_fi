"""Token-boundary and CPU sampling checks. No field model or API transcript."""
import unittest
import torch
import test_effect_muse as muse
from test_effect_sampling import register, encoded_context, decoded_context
from dcatpfi_tools.effect_distribution import Distribution, Row, NAMES, vocabulary
from dcatpfi_tools.effect_channels import Channels, SCRIPTS, WINDOW
from dcatpfi_tools.effect_han_data import COMPLEX_HAN as THIRD, SECOND
from dcatpfi_tools.effect_sampling import Sampling


class Tokens:
    def __init__(self):
        parts=['<|message|>','<|eom|>','<|eot|>','<|start|>','<eos>','<pad>','<misc>','<stop>',
               'to=self<|message|>', 'to=user<|message|>','<|eom|>to=user<|message|>甲',
               'to=fn<|message|>', 'to=','self','user','<|','message','|>']
        self.parts=list(dict.fromkeys(parts+list('甲乙丙丁春天城市早晨晴。二三四绿色橙あいうウ한국어бвг常用瑶鑫云麟x123')+
                                      sorted(THIRD)[:19]))
        self.ids={s:i for i,s in enumerate(self.parts)}
        self.all_special_ids=list(range(8))
        self.eos_token_id=4
        self.chat_template='to=self<|message|>...<|eom|>to=user<|message|>'

    def decode(self,ids,**_):return decoded_context(self.parts,ids)
    def encode(self,text,**_):return encoded_context(self.parts,text)
    def get_vocab(self):return self.ids.copy()
    def seq(self,*words):return tuple(self.ids[x] for x in words)


def phase(c,ids,*,slot=2,key='a',pos=0,extra=()):
    cursor=c.begin(slot,key,pos,len(ids),ids[-WINDOW:])
    row=Row(key,pos+len(ids)+len(extra)-1,42,(ids+extra)[-WINDOW:])
    return c.project(row,cursor,len(ids)+len(extra),len(extra))


def batch(tok,ids,accepted=0,drafts=(),local=(2,)):
    # A single local verification and one remote ordinary sampler.
    r=muse.Run(accepted,local=list(local))
    r.tokenizer=tok
    state=r.sampler.req_states
    state.all_token_ids.gpu=torch.zeros(3,256,dtype=torch.long)
    state.all_token_ids.gpu[0,:3]=torch.tensor([1,2,3])
    state.prefill_len.gpu[2]=2
    state.all_token_ids.gpu[2,2:len(ids)+2]=torch.tensor(ids)
    state.total_len.gpu[2]=len(ids)+2
    r.pos=len(ids)+1
    r.draft=[ids[-1],*drafts]+[4]*(5-len(drafts))
    return r


class ChannelsCPU(unittest.TestCase):
    def setUp(self):
        self.t=Tokens()
        self.c=Channels(self.t,True)

    def test_split_rolling_and_rebind(self):
        seq=self.t.seq
        init=seq('to=self<|message|>', '春','天','<|eom|>','to=','user','<|','message','|>')
        phases=[phase(self.c,init[:i]) for i in range(1,len(init)+1)]
        self.assertEqual(phases[0].channel,'reasoning')
        self.assertFalse(any(r.can_score for r in phases[:-1]))
        self.assertEqual((phases[-1].channel,phases[-1].tail),('body',()))
        s=init
        for n in range(95):
            s+=seq('甲')
            r=phase(self.c,s)
            self.assertTrue(r.can_score,(n,r))
            self.assertEqual(r.tail,seq('甲')*min(WINDOW,n+1))
        self.assertFalse(phase(self.c,s,key='other').can_score)
        self.assertFalse(phase(self.c,s,pos=7).can_score)
        self.c.forget(2)
        self.assertFalse(phase(self.c,s).can_score)
        self.assertEqual(phase(self.c,seq('to=fn<|message|>','甲')).channel,'tool')
        self.assertEqual(phase(self.c,seq('甲')).channel,'unknown')
        self.assertEqual(phase(self.c,seq('to=self<|message|>','甲','to=user<|message|>')).channel,'unknown')

    def test_conditioned_proposals_no_rejected_leak(self):
        seq=self.t.seq
        s=seq('to=self<|message|>','乙')
        self.assertEqual(phase(self.c,s,extra=seq('<|eom|>to=user<|message|>甲','丙')).tail,seq('丙'))
        self.assertFalse(phase(self.c,s+seq('丁')).can_score)
        self.assertTrue(phase(self.c,s+seq('<|eom|>','to=user<|message|>')).can_score)
        self.assertFalse(phase(self.c,s+seq('<|eom|>','to=fn<|message|>')).can_score)
        self.assertFalse(phase(self.c,s+seq('<|eom|>','to=user<|message|>','<|eot|>')).can_score)

    def test_rolled_dflash_trace_rejection_and_lifetime(self):
        t=self.t
        width=len(t.parts)
        ids=t.seq('to=self<|message|>','甲')
        drafts=t.seq('<|eom|>','to=user<|message|>','乙','丙','丁')
        r=batch(t,ids,0,drafts)
        h=Sampling(r,t,width,[4],42,NAMES[0],'high',spec=muse.SPEC,scope='body')
        h.attach()
        self.addCleanup(h.detach)
        register(r)
        x=torch.zeros((7,width))
        x[:,t.ids['天']]=2.
        x[:,:8]=-20.
        r.sample(x,r.batch)
        self.assertIsNone(h.reason)
        # A rejected speculative header temporarily enables scoring, never history.
        self.assertEqual(h.counts['changed'],0)
        self.assertEqual(h.counts['unreturned_changed'],3)
        self.assertEqual(h.counts['prefix_reasoning'],1)
        report=h.positions.report()
        point,=report['requests'].values()
        self.assertEqual(point['channels']['body'],0)
        self.assertEqual(h.counts['channel_skipped'],1)
        self.assertTrue(torch.equal(r.sampler.seen[:3],x[:3]))
        self.assertFalse(torch.equal(r.sampler.seen[3:6],x[3:6]))
        # Next committed history has a different token from the proposed header.
        r.sampler.req_states.all_token_ids.gpu[2,4]=t.ids['乙']
        r.sampler.req_states.total_len.gpu[2]=5
        r.pos+=1
        r.sample(x,r.batch)
        self.assertEqual(h.counts['prefix_reasoning'],2)
        register(r)
        r.sample(x,r.batch)
        self.assertEqual(h.positions.report()['omitted'],1)
        self.assertEqual(len(h.positions.report()['reused']),1)
        self.assertIsNone(h.reason)

    def test_strict_and_small(self):
        for size in (1,8,95,96,110):
            t=Tokens()
            t.parts=['<eos>']+sorted(SECOND-THIRD)+sorted(THIRD)[:size]
            t.ids={s:i for i,s in enumerate(t.parts)}
            t.all_special_ids=[0]
            t.eos_token_id=0
            pool={}
            _,rare=vocabulary(t,len(t.parts),report=pool)
            self.assertEqual((len(rare),pool['single'],pool['double']),(size,size,0))
            self.assertTrue(set(rare.values())<=THIRD)
            self.assertTrue(set(rare.values()).isdisjoint('北京云'))
        t=Tokens()
        t.parts=['x','龘','春','云','天']
        t.ids={s:i for i,s in enumerate(t.parts)}
        t.all_special_ids=[]
        info={}
        _,rare=vocabulary(t,len(t.parts),report=info)
        self.assertEqual(rare,{1:'龘'})
        self.assertEqual(info['single'],1)

    def test_phrase_and_reserved(self):
        t=self.t
        d=Distribution('MRv2',NAMES[0],'high',t,len(t.parts),[4],scope='body')
        s=t.seq('to=user<|message|>',*'春天早晨晴。城市绿色。春天')
        row=phase(d.channels,s)
        self.assertEqual(d._continuation(row),t.seq('早'))
        self.assertEqual(d._continuation(phase(d.channels,s+t.seq(*'早晨晴。'))),t.seq('城'))
        self.assertEqual(d._continuation(phase(d.channels,s+t.seq('。','。'))),t.seq('。'))
        x=torch.zeros(1,len(t.parts))
        x[0,4]=10.
        self.assertEqual(d.apply(x,[row])[1],0)
        x[0,4]=-9.
        x[0,2]=10.
        self.assertEqual(d.apply(x,[row])[1],0)
        self.assertEqual(d._continuation(Row('r',1,42,t.seq('丁','春','早','丁','春'),t.seq('丁'))),t.seq('春'))

    def test_script_density_caps_and_cooling(self):
        t=self.t
        width=len(t.parts)
        x=torch.full((600,width),-3.)
        x[:,t.ids['甲']]=0.
        for name,script in SCRIPTS.items():
            for level,rate in (('low',2),('medium',4),('high',11)):
                d=Distribution('MRv2',name,level,t,width,[4],scope='body')
                self.assertEqual(d.pool['strategy'],script)
                self.assertEqual(d.rare_rate,rate)
                p=t.seq('to=user<|message|>',*'春天早晨晴。')
                base=phase(d.channels,p)
                self.assertTrue(base.can_score)
                self.assertFalse(phase(d.channels,p+t.seq('x')).can_score)
                self.assertFalse(phase(d.channels,p+(d.pool_ids[0],)).can_score)
                self.assertFalse(phase(d.channels,p[:3]).can_score)
                self.assertFalse(phase(d.channels,t.seq('to=fn<|message|>',*'春天早晨晴。')).can_score)
                from dataclasses import replace
                rows=[replace(base,position=i) for i in range(len(x))]
                y,n,m=d.apply(x,rows)
                self.assertEqual(m,n)
                from dcatpfi_tools.effect_distribution import _key
                self.assertGreater(n,0)
                self.assertEqual(n,sum(_key(r)%100<rate for r in rows))
                self.assertLessEqual(float((x-y).abs().max()),d.cap)
                actual=set(torch.where(x!=y)[1].tolist())
                self.assertTrue(actual<=d.rare.keys())
                self.assertEqual(n,d.apply(x,rows[::-1])[1])
                rows=[replace(r,reserved=d.pool_ids) for r in rows]
                self.assertEqual(d.apply(x,rows)[1],0)
        with self.assertRaisesRegex(ValueError,'BODY_UNAVAILABLE'):
            Distribution('MRv2','effect.script_mix','high',muse.Tokenizer(),12,[7],scope='body')
