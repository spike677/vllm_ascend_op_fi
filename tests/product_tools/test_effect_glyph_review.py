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
