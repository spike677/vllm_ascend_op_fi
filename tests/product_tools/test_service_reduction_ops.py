"""Independent scalar BF16 addition and sum-order tests on real tensor layouts."""
import struct
import unittest
import torch

from fault_injection.b3.service_reduction_ops import orders, reduce_vocab


def bf(value):
    raw,=struct.unpack('>I',struct.pack('>f',value))
    raw=(raw+0x7fff+((raw>>16)&1))&0xffff0000
    return struct.unpack('>f',struct.pack('>I',raw))[0]


def left_fold(values):
    total=0.
    for value in values:
        total=bf(total+value)
    return total


def binary(values):
    if len(values)==1:
        return values[0]
    n=len(values)//2
    return bf(binary(values[:n])+binary(values[n:]))


class ReductionOrder(unittest.TestCase):
    def test_order_only_and_reverse(self):
        partials=torch.tensor([256,1,-256,1],dtype=torch.bfloat16).reshape(-1,1,1)
        self.assertEqual([t.item() for t in orders(partials)],[1,2,1])
        self.assertTrue(all(v.item()==4. for v in orders(torch.ones_like(partials))))

    def test_both_hidden_sizes_same_products_all_rows(self):
        for width in (2048,5120):
            # Construct each partial dot as one exact BF16 product. Both the
            # coordinate and the sign vary, including the last hidden column.
            x=torch.zeros(3,width,dtype=torch.bfloat16)
            w=torch.zeros(5,width,dtype=x.dtype)
            source=[256.,1.,-256.,1.,.25,-.25,64.,1.]*4
            for k,value in enumerate(source):
                feature=(k+1)*(width//32)-1
                x[:,feature]=torch.tensor([1.,-1.,.5])
                for col in range(len(w)):
                    w[col,feature]=value if k>=col else 0.
            saved=(x.clone(),w.clone())
            with torch.inference_mode():
                actual=reduce_vocab(x,w,groups=32)
            for v in actual:
                self.assertEqual(v.dtype,x.dtype)
                self.assertEqual(tuple(v.shape),(3,5))
            for i,q in enumerate((1.,-1.,.5)):
                for j in range(5):
                    terms=[0.]*j+[q*s for s in source[j:]]
                    self.assertEqual([v[i,j].item() for v in actual],
                                     [left_fold(terms),left_fold(reversed(terms)),binary(terms)])
            self.assertTrue(torch.equal(saved[0],x) and torch.equal(saved[1],w))

    def test_reject_layout_and_unbalanced_or_empty(self):
        x=torch.ones(1,640,dtype=torch.bfloat16)
        w=torch.ones(3,640,dtype=x.dtype)
        for h,p,n in ((x,w,0),(x,w,3),(x,w,64),(x,w,True),(x,w.float(),16),
                      (x[:0],w,16),(x,w[:,:512],16),(x,w.T.contiguous().T,16)):
            with self.subTest(k=n),self.assertRaises((RuntimeError,ValueError)):
                reduce_vocab(h,p,groups=n)
        with self.assertRaises((RuntimeError,ValueError)):
            orders(torch.zeros(3,1,4,dtype=x.dtype))
        with self.assertRaises((RuntimeError,ValueError)):
            orders(torch.zeros((),dtype=x.dtype))

class ReadOrder(unittest.TestCase):
    def run_local(self,member,rows,fault=None):
        from types import SimpleNamespace as NS
        from fault_injection.b3.service_reduction_read import OrderRead
        x=torch.ones(3,512,dtype=torch.bfloat16)
        w=torch.zeros(5,512,dtype=x.dtype)
        w[:,::16]=torch.tensor([256,1,-256,1]+[0]*28,dtype=x.dtype)
        oracle=OrderRead(x,w,groups=32,valid=rows,member=member)
        head=NS(weight=w,org_vocab_size=10,num_embeddings=10)
        calls=[]
        def collect(value):
            calls.append(value)
            rank=[torch.zeros_like(value),torch.zeros_like(value)]
            rank[member]=value
            joined=torch.cat(rank,dim=1)
            if fault=='corrupt':
                joined[:,member*5]+=1
            return joined
        with oracle:
            result=torch.nn.functional.linear(x,w.clone() if fault=='wrong_weight' else w)
        saved=result.clone()
        joined=oracle.gather(collect,result)
        self.assertEqual(len(calls),1)
        self.assertTrue(torch.equal(result,saved))
        self.assertTrue(torch.equal(w,head.weight))
        return oracle.review(joined,head,sample=True),calls[0],saved

    def test_active_subset_and_discard(self):
        for member in (0,1):
            record,sent,old=self.run_local(member,(0,2))
            self.assertEqual(record['order_deltas'],10)
            self.assertEqual(record['received'],record['reverse'])
            self.assertNotEqual(record['forward'],record['reverse'])
            self.assertEqual(record['valid'],[0,2])
            self.assertTrue(torch.equal(sent[1],old[1]))
            self.assertTrue((sent[[0,2]]==2).all())
            record,sent,old=self.run_local(member,())
            self.assertIsNone(record)
            self.assertTrue(torch.equal(sent,old))

    def test_invalid_input_still_joins_once(self):
        for fault,rows,reason in (('wrong_weight',(0,),'ORDER_LINEAR_SOURCE'),
                                  ('corrupt',(1,),'ORDER_RECEIVER'),
                                  (None,(0,0),'ORDER_ROWS')):
            with self.subTest(fault=fault),self.assertRaisesRegex(ValueError,reason):
                self.run_local(1,rows,fault)
