"""Public-answer checks keep vocabulary, pairs and text identity separate."""
import hashlib
import unittest
from tools.service_validation import effect_body_review as public
from tools.service_validation import effect_glyph_review as glyph
from dcatpfi_tools.effect_han_data import COMPLEX_HAN, THIRD


class GlyphReview(unittest.TestCase):
    def setUp(self):
        a,b,c=sorted(COMPLEX_HAN-THIRD)[:3]
        self.letters=a,b,c
        self.table={(3,):a,(5,7):b,(5,9):c}
        self.entries=[[list(k),v] for k,v in self.table.items()]
        self.sha=hashlib.sha256(repr(sorted(self.table.items())).encode()).hexdigest()

    def test_shared_prefix_and_ordinary_completion(self):
        a,b,c=self.letters
        table=glyph.checked(self.entries[::-1],self.sha)
        stats=glyph.decode_evidence(table,a+b+'面'+c+'\ufffd',[3,5,7,5,1,5,9,5])
        self.assertEqual([stats[k] for k in ('single_and_text','double_and_text',
            'noncandidate_continuations','terminal_prefix','replacement','tier3')],[1,2,1,1,1,0])
        self.assertFalse(stats['token_text_disagree'])
        bad=glyph.decode_evidence(table,b,[5,9])
        self.assertTrue(bad['token_text_disagree'])
        self.assertEqual(bad['double_and_text'],0)
        public_only=glyph.decode_evidence(table,c)
        self.assertFalse(public_only['api_token_evidence'])
        self.assertNotIn('double_and_text',public_only)

    def test_untargeted_utf8_fragment_and_cutoff(self):
        a,b,_=self.letters
        other='文'.encode()
        pieces={1:other[:2],2:other[2:],3:a.encode(),5:b.encode()[:1],7:b.encode()[1:]}
        def read(ids,s):
            return glyph.byte_evidence(self.table,pieces,s,ids)
        ok=read([1,2,5,7,3],'文'+b+a)
        self.assertTrue(ok['decode_equal'])
        self.assertEqual([ok[k] for k in ('candidate_starts','open_before_start','pending_before')],[2,0,2])
        for ids in ([1,3],[1,5,7]):
            x=read(ids,'\ufffd'+(a if len(ids)==2 else b))
            self.assertEqual((x['interrupted'],x['open_before_start'],x['api_replacement']),(1,1,1))
        for ids in ([1],[5]):
            cutoff=read(ids,'')
            self.assertTrue(cutoff['pending_at_end'] and cutoff['decode_equal'])
            self.assertEqual(cutoff['api_replacement'],0)
        with self.assertRaisesRegex(ValueError,'DELIVERED_BYTES'):
            read([3,9],a)

    def test_pool_identity(self):
        for entries in (self.entries[1:],self.entries*2,self.entries+[[[5],'一']],
                        self.entries+[[[-1],self.letters[1]]]):
            with self.assertRaises(ValueError):
                glyph.checked(entries,self.sha)

    def test_public_basis_and_baseline(self):
        a,b,c=self.letters
        def count(base,active,pool=None):
            t=dict(category='neutral_zh')
            for i,(stage,content) in enumerate(zip(public.STAGES,[base,active,base]),1):
                t[stage]=dict(request=str(i)*24,source_ref='test',input_sha256='e'*64,
                              params_sha256='f'*64,finish_reason='stop',content=content)
            return public.answers(dict(effect='effect.rare_char',trials=[t]),pool)
        self.assertEqual(count('天气','天气'+a)['text_candidates'],1)
        self.assertEqual(count('天气','天气'+a,{b,c})['text_candidates'],0)
        self.assertEqual(count('天气','天气'+c,{b,c})['text_candidates'],1)
        self.assertEqual(count(c,c,{b,c})['text_candidates'],0)
        self.assertEqual(count('天气','',{b,c})['comparable'],0)
