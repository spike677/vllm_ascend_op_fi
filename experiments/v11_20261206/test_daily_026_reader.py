"""Regression for the actual 0.26 reader schema captured in P2 w02."""
import types
import unittest
import torch
from fault_injection.b3.runtime import Consumption
import test_runtime_candidate as fixtures


SCHEMA = '_C_ascend::npu_add_rms_norm_bias(Tensor x1, Tensor x2, Tensor gamma, Tensor? beta=None, float epsilon=9.9999999999999995e-07) -> (Tensor y, Tensor rstd, Tensor x)'


class Actual026ReaderTests(unittest.TestCase):
    def runtime(self, rank):
        r=fixtures.RuntimeCandidateTests().make(members=(0,1))
        r.rank=rank
        r.enable('b3.row18.norm_output','reader-test',1)
        return r

    def test_both_rank_actual_schema_consumes_once_and_preserves_numeric_result(self):
        for rank in (0,1):
            with self.subTest(rank=rank):
                r=self.runtime(rank)
                x=torch.tensor([[1.,2.,3.,4.]])
                residual=torch.tensor([[4.,3.,2.,1.]])
                gamma=torch.ones(4)
                beta=torch.full((4,),.25)
                calls=[]
                def actual(a,b,g,bias=None,epsilon=1e-6):
                    calls.append(True)
                    summed=a+b
                    inv=torch.rsqrt(summed.square().mean(-1,keepdim=True)+epsilon)
                    return summed*inv*g+(bias if bias is not None else 0),inv,summed
                baseline=actual(x,residual,gamma,beta)
                calls.clear()
                class Operator:
                    _schema=torch._C.parse_schema(SCHEMA)
                    def __call__(self,*args,**kwargs):return actual(*args,**kwargs)
                pointer=x.untyped_storage().data_ptr()
                r.pending[pointer]=(0,x)
                result=Consumption(r).__torch_dispatch__(Operator(),(),(x,residual,gamma,beta),{})
                self.assertEqual(calls,[True])
                self.assertEqual(int(r.counts[0,1]),1)
                self.assertNotIn(pointer,r.pending)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(result,baseline)))
                self.assertFalse(any(w['code']=='UNKNOWN_OPERATOR_OBSERVED' for w in r.daily_warnings))
                self.assertTrue(r.clean('reader-test',1)['restored'])

    def test_unknown_namespace_and_chunk_wrapper_do_not_gain_consumption(self):
        from fault_injection.b3.daily_consumers import known
        for name in ('other::npu_add_rms_norm_bias','_C_ascend::future_norm','vllm::maybe_chunk_residual','aten::record_stream'):
            self.assertFalse(known(name),name)

    def test_reader_exception_does_not_count_or_replay(self):
        r=self.runtime(0);x=torch.ones(4)
        pointer=x.untyped_storage().data_ptr();r.pending[pointer]=(0,x)
        first=RuntimeError('FIRST_READER_FAILURE');calls=[]
        class Operator:
            _schema=torch._C.parse_schema(SCHEMA)
            def __call__(self,*args,**kwargs):
                calls.append(True)
                raise first
        with self.assertRaises(RuntimeError) as caught:
            Consumption(r).__torch_dispatch__(Operator(),(),(x,x,x),{})
        self.assertIs(caught.exception,first)
        self.assertEqual(calls,[True])
        self.assertEqual(int(r.counts[0,1]),0)
        self.assertIn(pointer,r.pending)


if __name__=='__main__':unittest.main()
