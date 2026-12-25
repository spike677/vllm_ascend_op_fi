"""Cut-safety at UTF-8, length, channel and native stop boundaries."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
import torch

from dcatpfi_tools.effect_distribution import Distribution, Row, NAMES
from test_effect_han_pairs import Mixed, Pieces
from test_effect_sampling import W, scores
from test_effect_channels import phase
from test_effect_repeat import extend
from test_effect_think import ThinkTokens


class Bytes(Mixed):
    def __init__(self, *, silent=False):
        super().__init__()
        self.silent=silent
        self.ch=next(iter(self.tokens))
        self.raw=self.ch.encode('utf8')
        self.model=NS(decode_single_token_bytes=self.piece)

    def piece(self,i):
        return {4:self.raw[:2],8:self.raw[2:],5:b'\xe8\x9b'}.get(i,b'x')

    def decode(self,ids,**kw):
        if ids and ids[-1]==4:
            return '' if self.silent else '\ufffd'
        return super().decode(ids,**kw)


class GlyphCuts(unittest.TestCase):
    def test_never_boost_an_incomplete_byte_even_if_two_positions_remain(self):
        for t in (Bytes(),Bytes(silent=True)):
            for scope in ('auto','generation'):
                for kind in ('MRv1','MRv2'):
                    d=Distribution(kind,NAMES[2],'high',t,W,[7],scope=scope)
                    d.rare_rate=100
                    self.assertFalse(d.pairs)
                    self.assertEqual(d.pool['double'],0)
                    x=scores(4)
                    rows=[Row('a',1,7,(1,2),remaining=n) for n in (None,1,2,128)]
                    y,changed,_=d.apply(x,rows)
                    self.assertEqual(changed,4)
                    self.assertTrue(torch.equal(x[:,4],y[:,4]))
                    self.assertEqual(set(torch.where(x!=y)[1].tolist()),{3})
                    broken=replace(rows[-1],tail=(1,2,4))
                    self.assertEqual(d.apply(x[:1],[broken])[1],0)

    def test_auto_does_not_reuse_a_generation_pair_cache(self):
        t=Mixed()
        cache={}
        for scope in ('generation','auto','auto'):
            d=Distribution('MRv2',NAMES[2],'high',t,W,[7],cache,scope=scope)
            if scope=='auto':
                self.assertFalse(d.pairs)
                self.assertEqual(d.pool['single'],3)
        self.assertTrue(d.pool['cache_hit'])

    def test_pair_without_a_safe_cut_and_no_whole_tokens_refuses_prepare(self):
        t=Bytes()
        t.tokens=Pieces().tokens
        with self.assertRaisesRegex(ValueError,'NO_RARE_TOKENS'):
            Distribution('MRv2',NAMES[2],'high',t,W,[7],scope='auto')

    def test_opaque_two_id_glyph_requires_length_and_legal_successor(self):
        d=Distribution('MRv2',NAMES[2],'high',Pieces(),W,[7],scope='auto')
        d.rare_rate=100
        rows=[Row('a',1,9,(),remaining=n) for n in (None,0,1,2,3,4)]
        x=scores(len(rows))
        x[4,7]=1.
        x[5,8:10]=-torch.inf
        y,n,m=d.apply(x,rows)
        self.assertEqual((n,m),(1,1))
        self.assertEqual(torch.where(y!=x)[0].tolist(),[3])
        self.assertEqual(torch.where(y!=x)[1].tolist(),[4])

    def test_body_start_and_stop_with_byte_fragment_or_shared_marker(self):
        t=extend(ThinkTokens(),'残','半','合')
        raw={t.ids['残']:b'\xe4',t.ids['半']:b'\xb8',t.ids['合']:b'\x81',
             t.ids['甲</think>乙']:b'</think>\xe4'}
        t.model=NS(decode_single_token_bytes=lambda i:raw.get(i,t.parts[i].encode()))
        for scope in ('body','auto'):
            d=Distribution('MRv2',NAMES[2],'high',t,len(t.parts),[4],scope=scope)
            d.rare_rate=100
            c=d.channels
            prefix=t.seq('<think>','甲','</think>')
            rows=[phase(c,prefix),phase(c,prefix+t.seq('残')),
                  phase(c,prefix+t.seq('残','半')),phase(c,prefix+t.seq('残','半','合')),
                  phase(c,prefix+t.seq('<tool_call>')),
                  phase(c,t.seq('<think>','甲</think>乙'))]
            x=torch.zeros(len(rows),len(t.parts))
            x[:,t.ids['天']]=2.
            y,_,_=d.apply(x,[replace(row,remaining=1) for row in rows])
            self.assertEqual(torch.where((x!=y).any(-1))[0].tolist(),[0,3])
            self.assertTrue(set(torch.where(y!=x)[1].tolist())<=set(d.pool_ids))
