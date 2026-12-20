import unittest
from tools.service_validation.paired_text_archive import controls_for


class Controls(unittest.TestCase):
    def setUp(self):
        self.row=dict(index=1,input_sha256='a',prompt_sha256='b',cached=[0]*3,tokens=[[3],[4],[5]])
        self.passes=[dict(image=1,request='a',prompt='b',cached=c,tokens=[t])
                     for c,t in [(128,5),(0,3),(0,5)]]

    def test_cache_mask_preserves_pass_index(self):
        x=controls_for(self.row,self.passes)
        self.assertEqual(x['pass_numbers'],[1,2])
        self.assertEqual(x['matching_passes'],[[1],[],[2]])
        self.assertEqual(x['cache_excluded'],[dict(phase=0,tokens=[5])])
        for p in self.passes:
            p['cached']=128
        x=controls_for(self.row,self.passes)
        self.assertEqual((x['matching_passes'],x['distinct']),([[],[],[]],0))

    def test_other_mismatches_always_refused(self):
        for key in ('image','request','prompt','cached'):
            with self.assertRaisesRegex(ValueError,'CONTROL_PROMPT'):
                controls_for(self.row,[dict(self.passes[0],**{key:None}),*self.passes[1:]])
        self.row['cached'][-1]=128
        with self.assertRaisesRegex(ValueError,'CONTROL_BASE_CACHE'):
            controls_for(self.row,self.passes)
