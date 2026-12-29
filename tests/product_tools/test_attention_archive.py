import unittest
from copy import deepcopy

import attention_evidence as audit
import attention_survey as driver
from tools.service_validation import service_trial21 as trial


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

class MatchedRows(unittest.TestCase):
    def pairs(self):
        samples=[]
        for i,n in enumerate((91,512,514,4096)*2):
            row=record(n)
            if n==4096:
                row.update(raw='1'*64)
            samples.append(item(i,n,row))
        return samples

    def test_equal_prefix_is_not_equal_operand(self):
        samples=self.pairs()
        a,=audit.same_input_controls(samples,audit.compare(samples))
        self.assertTrue(a['comparable'] and a['changed_in_both'])
        self.assertFalse(a['reduction_order_proven'])
        samples[3]['steps']['0'][0]['rows'][0]['k']='0'*64
        b,=audit.same_input_controls(samples,audit.compare(samples))
        self.assertFalse(b['comparable'])
        self.assertFalse(b['changed_in_both'])
        self.assertEqual(b['input_mismatches'],[['k'],[]])

    def test_equal_rows_on_different_paths_are_not_shape_controls(self):
        samples=self.pairs()
        for i in (3,7):
            samples[i]['steps']['0'][0]['rows'][0].update(path='gbsa_union',blocks=[8,4])
        r,=audit.same_input_controls(samples,audit.compare(samples))
        self.assertEqual(r['path_change'],[True,True])
        self.assertEqual(r['stable'],[True,True])
        self.assertFalse(r['comparable'] or r['changed_in_both'])

    def test_same_shape_drift(self):
        samples=self.pairs()
        samples[4]['steps']['0'][0]['rows'][0]['raw']='2'*64
        b,=audit.same_input_controls(samples,audit.compare(samples))
        self.assertEqual(b['stable'],[False,True])
        self.assertFalse(b['comparable'])

    def test_same_operator_name_can_still_change_the_call(self):
        for key,before,after in (('direct',True,False),('residual',1,0),('mode',1,3),
                                 ('page_size',128,64),('replay',False,True)):
            samples=self.pairs()
            for sample in samples:
                sample['steps']['0'][0]['rows'][0][key]=after if sample['length']==4096 else before
            with self.subTest(key=key):
                control,=audit.same_input_controls(samples,audit.compare(samples))
                self.assertEqual(control['path_change'],[True,True])
                self.assertEqual(control['input_mismatches'],[[],[]])
                self.assertTrue(all(control['stable']))
                self.assertFalse(control['comparable'] or control['changed_in_both'])

    def test_shape_includes_sparse_indices_metadata_and_compressed_indices(self):
        a=record()
        for key in ('sparse_shape','metadata_shape','cmp_shape'):
            with self.subTest(key=key):
                left=dict(a,**{key:[1,8,512]})
                right=dict(a,**{key:[1,8,1024]})
                p,=audit.compare([item(0,91,left),item(3,4096,right)])
                self.assertTrue(p['same_operands'] and p['shape_change'])
                self.assertFalse(p['path_change'])
        self.assertEqual(audit.call_changes(a,dict(a,pages=[[0,9]])),(False,False))

    def test_real_decode_only(self):
        c=record(1)
        c.update(path='csa',position=514,ratio=2,cmp_keys=257,cmp_unique=256,keys=128)
        request=item(2,514,c)
        step=request['steps']['0'][0]
        step.update(first=514,length=1)
        decode,=audit.decode_rows([request])
        self.assertEqual((decode['logical_keys'],decode['compressed_keys'],decode['distinct']),(128,257,256))
        self.assertIsNone(decode['reduction_partition'])
        self.assertIsNone(decode['tiling_key'])
        step.update(first=513)
        self.assertEqual(audit.decode_rows([request]),[])

    def test_finite_partition_example(self):
        # Same 513 positions and scores. Change only the FP32 partial sum boundaries.
        from struct import pack,unpack
        def rounded(s):
            return unpack('f',pack('f',s))[0]
        def fold(xs):
            acc=0.
            for x in xs:
                acc=rounded(acc+x)
            return acc
        values=[0.]*513
        values[0],values[256],values[257]=1.,2.**-24,-1.
        def partial(width):
            return fold(fold(values[n:n+width]) for n in range(0,len(values),width))
        self.assertEqual(partial(512),0)
        self.assertEqual(partial(256),2.**-24)
        self.assertEqual(sum(values),2.**-24)
        self.assertNotEqual(rounded(partial(256)/513),rounded(partial(512)/513))

class ArchiveSelection(unittest.TestCase):
    def test_only_manifest_retained(self):
        from tools.service_validation.replay.receipts import attention_completion
        data={'in/inputs.json':b'{"attention_survey.py":"test"}',
              'device/completed.json':b'{"attention_survey":true}'}
        info=dict(build=dict(sha256=trial.ATTENTION_WHEEL),native_preflight=dict(measure=True))
        self.assertTrue(attention_completion(data,info))
        for name in data:
            with self.assertRaisesRegex(ValueError,'ATTENTION_ARTIFACT'):
                attention_completion(data|{name:b'{}'},info)
        for change in (dict(build=dict(sha256=trial.MASS_WHEEL)),dict(native_preflight=dict(measure=False))):
            with self.assertRaisesRegex(ValueError,'ATTENTION_ARTIFACT'):
                attention_completion(data,info|change)
        self.assertFalse(attention_completion({'in/inputs.json':b'{}'},info))
