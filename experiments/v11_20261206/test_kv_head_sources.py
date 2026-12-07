import functools
import unittest
import torch
from fault_injection.b3.kv_head_sources import collect


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.ones(4,8));self.weight.output_dim=0
        self.weight.weight_loader=self.weight_loader;self.custom_op=None
    def weight_loader(self,*args):raise AssertionError('Must never invoke loader')


class HeadSourceTests(unittest.TestCase):
    def test_actual_bound_loader_recorded_without_loading_or_inferring_heads(self):
        p=Projection();facts,refs,sources=collect(p)
        self.assertTrue(facts['complete']);self.assertFalse(facts['binding_granted'])
        self.assertEqual(facts['parameters']['weight']['fields']['output_dim'],0)
        self.assertTrue(all(len(s['source_sha256'])==64 for s in sources))
        self.assertNotIn('head_ids',facts)
        for obj,name,target,owner in refs:
            actual=getattr(obj,name);self.assertIs(getattr(actual,'__func__',actual),target)
            self.assertIs(getattr(actual,'__self__',None),owner)

    def test_foreign_or_wrapped_loader_not_inferred_from_qualname(self):
        for replace in (lambda p:Projection().weight_loader,lambda p:functools.partial(p.weight_loader),lambda p:lambda *a:None):
            p=Projection();p.weight.weight_loader=replace(p);facts,_,_=collect(p)
            self.assertFalse(facts['complete']);self.assertFalse(facts['parameters']['weight']['bound_to_projection'])
        self.assertFalse(collect(None)[0]['complete'])
