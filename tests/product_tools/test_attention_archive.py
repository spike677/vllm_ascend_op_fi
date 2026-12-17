import unittest
from copy import deepcopy

import attention_evidence as audit
import attention_survey as driver
import service_trial21 as trial


def record(length=91):
    return dict(path='gbsa', q_shape=[length,8,256], position=90, parent_row=90, local=90,
                blocks=[1,4], keys=91, page_size=128, pages=[[0,2]], dtype='torch.bfloat16',
                scale=1/16, mode=1, sink=None, k='b'*64, v='c'*64, query='a'*64,
                key_order='d'*64, raw='e'*64, actual_partition=None,actual_tiling_key=None)


def item(index,length,row):
    return dict(case=index,length=length,steps={'0':[dict(site='site',rows=[row])]})


class AttentionArchive(unittest.TestCase):
    def test_unarmed(self):
        artifact={'sha256':trial.ATTENTION_WHEEL}
        self.assertEqual(len(trial.catalogue(artifact)),29)
        for model,op in [('q4','roles-measure'),('v41','roles-long-measure')]:
            self.assertEqual(trial.reviewed_scope(artifact,dict(model=model, operation=op)),frozenset())
            for operation in ('roles','roles-load','roles-measure' if model=='v41' else 'roles-long-measure'):
                with self.assertRaises(ValueError):
                    trial.reviewed_scope(artifact,dict(model=model,operation=operation))
            cases=list(driver.cases(model=='v41'))
            self.assertEqual([len(a[0]) for a,_ in cases], [91,512,514,4096]*2)
            self.assertEqual([a[0][:91] for a,_ in cases], [cases[0][0][0]]*8)
            self.assertEqual(len({salt for _,salt in cases}), 8 if model=='q4' else 1)

    def test_operand_alignment(self):
        samples=[item(0,91,record()),item(3,4096,record(4096))]
        samples[1]['steps']['0'][0]['rows'][0].update(pages=[[0,5]],raw='0'*64)
        pair,=audit.compare(samples)
        self.assertTrue(pair['same_operands'] and pair['shape_change'] and pair['output_change'])
        for key in ('key_order','sink','query','v','k','scale','cmp_order','cmp_joint'):
            other=deepcopy(samples)
            other[1]['steps']['0'][0]['rows'][0][key]='5'*64
            pair,=audit.compare(other)
            self.assertEqual(pair['mismatch'],[key])
            self.assertFalse(pair['same_operands'])
        samples[0]['length']=90
        self.assertFalse(audit.compare(samples))

    def test_span(self):
        trace=[dict(site='site',first=0,last=90,length=91,rows=[record()])]
        for pos in (91,92):
            row=record(1)
            row.update(local=0, position=pos,parent_row=0)
            trace.append(dict(site='site',first=pos,last=pos,length=1,rows=[row]))
        self.assertIn('site',audit.span(trace,91,['site'],False))
        for i in range(3):
            with self.assertRaises(ValueError):
                audit.span(trace[:i]+trace[i+1:],91,['site'],False)
        bad=deepcopy(trace)
        bad[0]['rows'][0]['actual_partition']=512
        with self.assertRaisesRegex(ValueError,'TRACE_ROW'):
            audit.span(bad,91,['site'],False)

    def test_compressed(self):
        row=record()
        row.update(path='csa',ratio=2,left=127,mode=4,sink='3'*64,joint='4'*64,
                   cmp_order='1'*64,cmp_slot_digest='2'*64,cmp_joint='5'*64,
                   cmp_causal=45,cmp_bound=45,cmp_unique=44,cmp_keys=45)
        audit.validate_row(row,True)
        for value in (dict(cmp_causal=46),dict(cmp_unique=46),dict(cmp_bound=44),dict(cmp_joint=None)):
            with self.assertRaisesRegex(ValueError,'TRACE_CSA'):
                audit.validate_row(row|value,True)
