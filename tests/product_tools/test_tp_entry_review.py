"""Falsifiable per-member controls for the offline TP SUM reviewer."""
import copy
import unittest

import torch

from fault_injection.b3.service_tp_operand import prepare
from fault_injection.b3.service_tp_trace import sample
from tools.service_validation.tp_entry_review import replay


def observations(q4=True):
    width=2048 if q4 else 5120
    items=[prepare(torch.arange(width,dtype=torch.float32).remainder(m).bfloat16().view(1,-1),1,width)
           for m in (17,23)]
    output=items[0].tensor+items[1].tensor
    rows=[]
    for item in items:
        src=sample(item.tensor)
        src['stream']=3
        recv=dict(sample(output),stream=3,ptr=src['ptr'])
        ptr=src['ptr'] if q4 else output.data_ptr()
        rows.append(dict(send=src,received=recv,step=1,request='a'*64,members=1,rows=1,
                         reader=ptr,published=ptr,linear=src['ptr'],source=item.original_sha256,
                         source_unchanged=True,changed=item.changed,scale_bits=item.step_fp32))
    return rows


class SumReview(unittest.TestCase):
    def test_distinct_members_and_alias(self):
        for q4 in (True,False):
            data=observations(q4)
            self.assertGreater(replay(data,q4,1)['different'],0)
            with self.assertRaises(ValueError):
                replay(data,not q4,1)

    def test_corrupt_receipts(self):
        data=observations()
        for field, value in [('scale_bits','00000000'),('request','f'*64),('reader',1),
                             ('step',2),('source_unchanged',False)]:
            with self.assertRaises(ValueError):
                replay([data[0],dict(data[1],**{field:value})],True,1)
        for op in ('send','received'):
            rows=copy.deepcopy(data)
            rows[1][op]['words'][0]=12345
            with self.assertRaises(ValueError):
                replay(rows,True,1)
