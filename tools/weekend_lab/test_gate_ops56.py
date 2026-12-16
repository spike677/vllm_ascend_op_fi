"""Independent gate reference and counterexamples for eager shared experts."""
from types import SimpleNamespace as NS
import unittest
import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_gate_ops import leading_bit, reduce_gate

C = NS(mode='gate_precision', gain=1)


class GateControl(unittest.TestCase):
    def test_integer_truncation_around_powers_without_float_cast(self):
        edges={0, -(2**31), 2**31-1}
        for n in range(31):
            for i in (-1,0,1):
                for sign in (1,-1):
                    edges.add(sign*((1<<n)+i))
        values=sorted(edges)
        expected=[(1 if v>0 else -1) << (abs(v).bit_length()-1) if v else 0 for v in values]
        t=torch.tensor(values,dtype=torch.int32)
        self.assertEqual(leading_bit(t).tolist(),expected)
        self.assertEqual(t.tolist(),values)
        self.assertNotEqual(int(torch.tensor(2**26-1,dtype=torch.float32)),2**26-1)

    def test_both_paths_padded_mixed_lengths_and_unmodified_up(self):
        for dtype in [torch.bfloat16,torch.int32]:
            a=torch.tensor([[3,-7,2,5],[31,-25,3,4],[0,1,-3,8],[15,63,7,-4],
                            [11,-15,5,1]], dtype=dtype)
            before=a.clone()
            r,m=reduce_gate(a,[Span('a',0,1),Span('b',2,4)],C,sample=True)
            self.assertTrue(torch.equal(before,a))
            self.assertNotEqual(r.data_ptr(),a.data_ptr())
            self.assertEqual(r.tolist(),[[2,-4,2,5],[31,-25,3,4],[0,1,-3,8],
                                         [8,32,7,-4],[11,-15,5,1]])
            self.assertEqual((m['changed'],m['changed_rows'],m['valid_rows']),(4,2,3))
            self.assertTrue(all(s['up']==s['up_after'] for s in m['segments']))
            self.assertIs(reduce_gate(r,[Span('a',0,1),Span('b',2,4)],C)[0],r)

    def test_gate_before_silu_is_not_after_the_product(self):
        x=torch.tensor([[1.75,3]],dtype=torch.bfloat16)
        y,_=reduce_gate(x,[Span('a',0,1)],C)
        def activate(s):
            return torch.nn.functional.silu(s[:,0].float())*s[:,1].float()
        # 1.75 -> 1 before SiLU. Rounding the product instead gives 4.
        self.assertAlmostEqual(activate(y).item(),2.1931758,5)
        self.assertTrue(4 < activate(x).item() < 5)
        with self.assertRaisesRegex(ValueError,'GATE_NONFINITE'):
            reduce_gate(torch.tensor([[float('nan'),2]],dtype=x.dtype),[Span('a',0,1)],C)

    def test_invalid_and_noop(self):
        blank=torch.zeros((2,4),dtype=torch.int32)
        trial=[Span('x',0,2)]
        for v,k,s in ((blank.float(),C,trial),(blank[:,1:],C,trial),
                      (blank,NS(mode='gate_precision',gain=True),trial),
                      (blank,C,[Span('a',0,2),Span('b',1,2)])):
            with self.assertRaises(ValueError):
                reduce_gate(v,s,k)
        r,m=reduce_gate(blank,trial,C,sample=True)
        self.assertIs(r,blank)
        self.assertEqual(m['changed'],0)

class DispatchRows(unittest.TestCase):
    def setUp(self):
        self.frame=({'status':'OBSERVED','token_row_status':'OBSERVED',
                     'request_ids':['a','b'],'token_row_ranges':{'a':[0,2],'b':[3,5]}},
                    {'a':2,'b':2})

    def test_replicated_weights_keep_request_intersections_and_allow_empty_member(self):
        from fault_injection.b3.service_gate_ops import dispatch_rows
        for tp in (2,8):
            seen=[]
            for member in range(tp):
                spans,local,start,total=dispatch_rows(self.frame,rows=(5+tp-1)//tp,
                    mode='SHARED_EXPERT_DATA_PARALLEL_ONLY',metadata=(5,(-5)%tp),
                    tp=tp,member=member)
                seen.extend((s.sequence,i+start) for s in local for i in range(s.start,s.stop))
                self.assertEqual(len(spans),2)
                self.assertEqual(total,5)
                if start>=5:
                    self.assertFalse(local)
            self.assertEqual(seen,[('a',0),('a',1),('b',3),('b',4)])

    def test_single_sequence_can_cross_a_member_boundary(self):
        from fault_injection.b3.service_gate_ops import dispatch_rows
        frame=({'status':'OBSERVED','token_row_status':'OBSERVED',
                'request_ids':['a'],'token_row_ranges':{'a':[0,5]}},{'a':5})
        for i in (0,1):
            _,local,start,_=dispatch_rows(frame,rows=3,mode='SHARED_EXPERT_DATA_PARALLEL_ONLY',
                                          metadata=(5,1),tp=2,member=i)
            self.assertEqual(local,(Span('a',0,3-i),))
            self.assertEqual(start,3*i)
            full,local,start,_=dispatch_rows(frame,rows=5,mode='TENSOR_PARALLEL',
                                             metadata=None,tp=2,member=i)
            self.assertEqual(full,local)
            self.assertEqual(start,0)

    def test_bad_metadata_or_unreviewed_axis(self):
        from fault_injection.b3.service_gate_ops import dispatch_rows
        standard=dict(rows=3,mode='SHARED_EXPERT_DATA_PARALLEL_ONLY',metadata=(5,1),tp=2,member=0)
        for patch in (dict(rows=2),dict(metadata=None),dict(member=2),dict(metadata=(5,0)),
                      dict(tp=1),dict(metadata=(3,3)),dict(mode='SEQUENCE_PARALLEL_ONLY'),
                      dict(mode='TENSOR_PARALLEL'),dict(metadata=(2,False))):
            with self.assertRaises(ValueError):
                dispatch_rows(self.frame,**dict(standard,**patch))
