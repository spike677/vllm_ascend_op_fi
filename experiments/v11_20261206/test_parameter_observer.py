import types
import unittest
import torch
from fault_injection.b3.parameter_observer import ParameterObserver,review_parameter_pages


class PlainLinear:
    def apply(self,layer,x,bias=None):return torch.nn.functional.linear(x,layer.weight,bias)


class ParameterObserverTests(unittest.TestCase):
    def test_real_linear_read_via_transpose_preserves_values_and_binding(self):
        scheme=PlainLinear();weight=torch.arange(12,dtype=torch.float32).reshape(3,4)
        layer=types.SimpleNamespace(weight=weight);x=torch.ones(2,4)
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['r'],req_id_to_index={'r':0}))
        observer=ParameterObserver(None,runner,rank=0)
        observer.observe_apply('head',layer,scheme,['weight'],[]);observer.installed=True
        with observer.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'r':2}),),{}):
            result=scheme.apply(layer,x)
        observer.remove()
        self.assertEqual(scheme.apply.__func__,PlainLinear.apply)
        self.assertNotIn('apply',vars(scheme))
        self.assertTrue(torch.equal(result,torch.nn.functional.linear(x,weight)))
        proof=review_parameter_pages([observer.page(0,256)],{'head:weight'})
        self.assertEqual(proof['status'],'OBSERVED')
        self.assertFalse(proof['injection_allowed'])

    def test_foreign_wrapper_is_not_replaced(self):
        scheme=PlainLinear();foreign=lambda *a:None;scheme.apply=foreign
        o=ParameterObserver(None,None,rank=0)
        with self.assertRaisesRegex(ValueError,'FOREIGN_APPLY'):o.observe_apply('head',None,scheme,['weight'],[])
        self.assertIs(scheme.apply,foreign)

    def test_no_matmul_or_wrong_parameter_is_not_consumption(self):
        class IgnoresWeight:
            def apply(self,layer,x):return x.clone()
        scheme=IgnoresWeight();layer=types.SimpleNamespace(weight=torch.ones(4,4));runner=types.SimpleNamespace()
        o=ParameterObserver(None,runner,rank=0);o.observe_apply('head',layer,scheme,['weight'],[]);o.installed=True
        with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'r':2}),),{}):scheme.apply(layer,torch.ones(2,4))
        o.remove()
        with self.assertRaisesRegex(ValueError,'NUMERIC_READ_UNPROVEN'):review_parameter_pages([o.page(0,256)],{'head:weight'})


if __name__=='__main__':unittest.main()
