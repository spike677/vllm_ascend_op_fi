import copy
import types
import unittest
from tools.b1_r2.visual_template import binding_proof, replace_visual, VISUAL_NAMES

class Target:
    def forward_oot(self, value):return value
    def __init__(self):self._forward_method=self.forward_oot

class VisualTemplate(unittest.TestCase):
    def test_exact_bound_class_function_required(self):
        target=Target()
        self.assertTrue(binding_proof(target)['class_forward_oot_same_function'])
        target._forward_method=Target().forward_oot
        with self.assertRaises(ValueError):binding_proof(target)
        def impostor(self,value):return value
        impostor.__qualname__=Target.forward_oot.__qualname__
        target._forward_method=types.MethodType(impostor,target)
        with self.assertRaises(ValueError):binding_proof(target)

    def test_exactly_nine_visual_specs_change(self):
        reference=dict(records=[{'identity':'unchanged'}], runtime_sha256='r'*64,
                       technical_review={n:dict(targets=['old'],review_sha256='a'*64) for n in VISUAL_NAMES|{'18.api_half'}})
        row=dict(rank=0,status='LIVE_VISUAL_IDENTITY_CAPTURED',binding=binding_proof(Target()),
                 targets=['live'],mechanisms=sorted(VISUAL_NAMES))
        rows=[row,dict(row,rank=1)]
        result=replace_visual(reference,rows,'b'*64)
        self.assertEqual(result['records'],reference['records'])
        self.assertEqual(result['technical_review']['18.api_half'],reference['technical_review']['18.api_half'])
        self.assertTrue(all(result['technical_review'][n]['targets']==['live'] for n in VISUAL_NAMES))
        with self.assertRaises(ValueError):replace_visual(reference,rows[:1],'b'*64)
        bad=copy.deepcopy(rows);bad[1]['binding']['class_forward_oot_same_function']=False
        with self.assertRaises(ValueError):replace_visual(reference,bad,'b'*64)

if __name__=='__main__':unittest.main()
