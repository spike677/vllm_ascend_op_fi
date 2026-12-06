import types
import unittest
import torch
from torch.utils._python_dispatch import _disable_current_modes
from fault_injection.b3.runtime import Consumption,Runtime
from fault_injection.b3.acceptance_trace import AcceptanceTrace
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

    def test_prefill_chunk_contiguous_branches_reach_one_actual_reader(self):
        global CURRENT
        for acceptance in (False,True):
            original=torch.arange(48,dtype=torch.float32).reshape(6,8);CURRENT=self.make(original)
            CURRENT.counts[0,0]=1
            if acceptance:
                CURRENT.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
                event=CURRENT.acceptance_trace.begin(site='gdn',frame=1,request_ids=['r'],eligible=True)
                CURRENT.acceptance_trace.prepare(event,original,original,original)
                CURRENT.acceptance_trace.applied(event)
                CURRENT.trace_pending={original.untyped_storage().data_ptr():(event,original)}
                CURRENT._trace_consumed=types.MethodType(Runtime._trace_consumed,CURRENT)
            before=original.clone()
            with Consumption(CURRENT):
                a,b=original.chunk(2,dim=-1)
                a=a.contiguous();b=b.contiguous()
                self.assertEqual(int(CURRENT.counts[0,1]),0)
                self.assertEqual(len(CURRENT.pending),3)
                result=core(a,b)
            self.assertTrue(torch.equal(result,before[:,:4]+before[:,4:]))
            self.assertEqual(CURRENT.counts.tolist(),[[1,1,0]])
            self.assertEqual(CURRENT.pending,{});self.assertEqual(CURRENT.pending_origins,{})
            if acceptance:self.assertTrue(CURRENT.acceptance_trace.summary()['complete'])

    def test_contiguous_alias_schema_can_allocate_without_becoming_a_reader(self):
        x=torch.arange(48,dtype=torch.float32).reshape(6,8);r=self.make(x);mode=Consumption(r)
        # NPU reports aten::contiguous directly (alias schema); CPU normally
        # decomposes it into clone. Exercise that exact observed dispatch entry.
        a,b=x.chunk(2,dim=-1)
        copied=[mode.__torch_dispatch__(torch.ops.aten.contiguous.default,(),(v,),{}) for v in (a,b)]
        self.assertTrue(all(v.is_contiguous() for v in copied))
        self.assertEqual(int(r.counts[0,1]),0);self.assertEqual(len(r.pending),3)
        result=observe(r,None,copied,lambda:copied[0]+copied[1])
        self.assertTrue(torch.equal(result,a+b));self.assertEqual(int(r.counts[0,1]),1)
        self.assertEqual(r.pending,{})

    def test_copy_without_reader_keeps_failure_visible_and_distinct_events_do_not_merge(self):
        from fault_injection.b3.consumer_aliases import copy_edges
        x=torch.ones((3,4));r=self.make(x)
        with Consumption(r):y=x.clone()
        self.assertEqual(int(r.counts[0,1]),0);self.assertEqual(len(r.pending),2)
        other=x.clone();p=other.untyped_storage().data_ptr();r.pending[p]=(0,other)
        copy_edges(r,[(x.untyped_storage().data_ptr(),0),(p,0)],[y])
        self.assertEqual(r.failure,'B3_CONSUMER_COPY_ATTRIBUTION_AMBIGUOUS')
        self.assertEqual(int(r.counts[0,1]),0)

    def test_sampler_float_conversion_carries_origin_until_real_argmax(self):
        for dtype in (torch.bfloat16,torch.float32):
            x=torch.tensor([[1.,5.,3.]],dtype=dtype);before=x.clone();r=self.make(x);r.counts[0,0]=1
            mode=Consumption(r)
            # Ascend exposes aten::to with an alias return schema even when
            # conversion allocates. CPU's normal Tensor.to may decompose it.
            converted=mode.__torch_dispatch__(torch.ops.aten.to.dtype,(),(x,torch.float32),{})
            self.assertEqual(converted.dtype,torch.float32)
            self.assertEqual(int(r.counts[0,1]),0)
            self.assertIn(converted.untyped_storage().data_ptr(),r.pending)
            with Consumption(r):result=converted.argmax(dim=-1)
            self.assertEqual(result.tolist(),[1]);self.assertEqual(r.counts.tolist(),[[1,1,0]])
            self.assertFalse(r.pending);self.assertFalse(r.pending_origins)
            self.assertTrue(torch.equal(x,before))

    def test_float_conversion_without_sampler_cannot_prove_consumption(self):
        x=torch.tensor([[float('nan'),2.]],dtype=torch.bfloat16);r=self.make(x)
        y=Consumption(r).__torch_dispatch__(torch.ops.aten.to.dtype,(),(x,torch.float32),{})
        self.assertEqual(int(r.counts[0,1]),0)
        self.assertIn(y.untyped_storage().data_ptr(),r.pending)
        self.assertTrue(torch.isnan(y[0,0]))
