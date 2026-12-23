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

class SingleTPContinuity(unittest.TestCase):
    @staticmethod
    def snapshots():
        import hashlib
        batches={}
        total=0
        kept=[]
        for wave,requests in enumerate((1,1,2,3)):
            steps=[]
            for _ in range(16):
                total+=1
                batches[str(requests)]=batches.get(str(requests),0)+1
                steps.append(dict(step=total,changed=1,request=f'{total:064x}',
                                  received=dict(sha256=f'{total*3:064x}')))
            kept.extend(steps)
            report=dict(group=[0,1],group_name='tp',monitor_active=True,native_proven=False,
                        first_failure=None,rejected=0,steps=total,receipts=kept[:32],
                        attempts=dict(hits=total,consumed=total,failed=0,skips=0),
                        changed_elements=total,batches=dict(batches),readers=total,sums=total,
                        unchanged_sources=total,missing=0,refusals=0,
                        membership_sha256=hashlib.sha256(''.join(x['request'] for x in kept).encode()).hexdigest(),
                        digest=hashlib.sha256(''.join(x['received']['sha256'] for x in kept).encode()).hexdigest())
            yield [dict(report,rank_index=i) for i in range(2)]

    def test_suffix_is_not_full_replay(self):
        from tools.service_validation.visual_cases import tp_continuity
        prior=None
        for i,(reports,requests) in enumerate(zip(self.snapshots(),[1,1,2,3],strict=True),1):
            result=tp_continuity(reports,prior,requests)
            self.assertEqual([r['steps'] for r in result],[16*i,16*i])
            self.assertEqual(result[0]['omitted'],max(0,16*i-32))
            self.assertEqual(result[0]['full_replay'],i<=2)
            prior=reports

    def test_missing_steps_and_false_receipts(self):
        from tools.service_validation.visual_cases import tp_continuity
        a,b,c,d=self.snapshots()
        for edit in (lambda x:x.pop(),lambda x:x.reverse(),
                     lambda x:x[0].update(readers=32),
                     lambda x:x[1]['receipts'].pop(),
                     lambda x:x[1].update(digest=b[1]['digest']),
                     lambda x:x[1].update(batches={'1':48}),
                     lambda x:x[0]['attempts'].update(failed=1),
                     lambda x:x[1]['attempts'].update(hits=32),
                     lambda x:x[1].update(changed_elements=32),
                     lambda x:x[0]['receipts'][0].update(request='d'*64)):
            altered=copy.deepcopy(c)
            edit(altered)
            with self.assertRaises(ValueError):
                tp_continuity(altered,b,2)
        with self.assertRaises(ValueError):
            tp_continuity(d,a,3)
