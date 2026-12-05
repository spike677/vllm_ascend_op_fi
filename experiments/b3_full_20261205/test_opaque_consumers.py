import types
import unittest
import torch
from torch.utils._python_dispatch import _disable_current_modes
from fault_injection.b3.runtime import Consumption
from fault_injection.b3.opaque_consumers import observe,READER

CURRENT=None


@torch.library.custom_op('b3_opaque_test::core',mutates_args=())
def core(a:torch.Tensor,b:torch.Tensor)->torch.Tensor:
    def kernel():
        with _disable_current_modes():return a+b
    return observe(CURRENT,kernel,(a,b),kernel)


class OpaqueTests(unittest.TestCase):
    def make(self,x):
        return types.SimpleNamespace(pending={x.untyped_storage().data_ptr():(0,x)},
            counts=torch.zeros((1,3),dtype=torch.int64),acceptance_trace=None,
            measurement=True,targets=['gdn.in_proj_ba'],consumer_operations=[],
            weight_pointers={},kv_pointers={},kv_ledger=None,failure=None)

    def test_nested_opaque_numeric_reader_counted_once_after_real_call(self):
        global CURRENT
        a=torch.ones((2,4));b=torch.ones_like(a)*2;CURRENT=self.make(a)
        with Consumption(CURRENT):out=core(a,b)
        self.assertTrue(torch.equal(out,a+b));self.assertEqual(int(CURRENT.counts[0,1]),1)
        self.assertEqual(CURRENT.pending,{})
        self.assertTrue(any(x['operator']==READER for x in CURRENT.consumer_operations))

    def test_failing_kernel_or_unrelated_arguments_do_not_claim_consumption(self):
        x=torch.ones(2);r=self.make(x);calls=[]
        def failed():calls.append(1);raise RuntimeError('kernel failed')
        with self.assertRaisesRegex(RuntimeError,'kernel failed'):observe(r,failed,(x,),failed)
        self.assertEqual(calls,[1]);self.assertEqual(int(r.counts[0,1]),0);self.assertTrue(r.pending)
        other=x.clone();observe(r,None,(other,),lambda:other+1)
        self.assertEqual(int(r.counts[0,1]),0);self.assertTrue(r.pending)
