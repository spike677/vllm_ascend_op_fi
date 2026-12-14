import copy,unittest
from axes17 import load,counts
from review_qkv17 import deviation
from review_qvision17 import check

class Findings(unittest.TestCase):
    def test_evidence(self):
        for key in ['q4','v41']:
            doc=load('active41-'+key+'.json')
            self.assertEqual([r['row'] for r in doc['rows']],list(range(1,42)))
            self.assertEqual([r['row'] for r in doc['rows'] if r['injection_proven']],doc['injection_rows'])
            for row in doc['rows']:
                self.assertTrue(all(row[k] for k in ('injection','conformance','inference','recovery')))
                if row['injection_proven']:self.assertTrue(row['evidence'])
            self.assertFalse(doc['qualification_granted'])
    def test_domains(self):
        rows=load('dcat-blue-1214-q4-qfollow-r3-review.json')['rows']
        for i in [2,3,6,9,14,15,18,20,22,30,31,40]:
            item=rows[str(i)]
            self.assertTrue(item['local_deviation'] and item['token_restored'])
            for w in item['evidence']['inject']:
                self.assertTrue(deviation(i,w))
                for k in ('writes','reads','restored','changed'):
                    self.assertFalse(deviation(i,{**w,k:0}))
                v=copy.deepcopy(w)
                del v['steps'][0]['output']
                self.assertFalse(deviation(i,v))
        self.assertFalse(deviation(22,rows['6']['evidence']['inject'][0]))
        self.assertFalse(deviation(6,rows['22']['evidence']['inject'][0]))
        v=copy.deepcopy(rows['20']['evidence']['inject'][0])
        v['steps'][1]['shape'][0]=2
        self.assertFalse(deviation(20,v))
    def test_reader(self):
        s=dict(original_preserved=True,reader='aten.add.Tensor',incoming=[4,3,2,16,16],actual=[4,3,2,31,31],
            shape=[4,1152,1,1,1],before=['x','b','c'],used=['p','b','c'],sum='s'*64,output='o'*64)
        check(17,s,True)
        for change in [dict(reader=''),dict(used=s['before']),dict(original_preserved=False),dict(actual=s['incoming'])]:
            with self.assertRaises(AssertionError):check(17,dict(s,**change),True)
    def test_missing_rank(self):
        ok=dict(writes=1,reads=1,changed=1)
        nil=dict(writes=0,reads=0,changed=0)
        self.assertTrue(counts(12,[ok,nil]))
        self.assertFalse(counts(2,[ok,nil]))
        self.assertFalse(counts(12,[ok,dict(nil,reads=1)]))
        with self.assertRaises(AssertionError):counts(12,[ok])

    def test_scale_kept(self):
        import torch
        from qround17 import floor_only
        from qround_1214 import build
        x=torch.tensor([[-1.2,0.8,-.2,1.7],[2.6,-1.1,-4.1,.2]])
        scales=torch.tensor([1.,.5])
        original=scales.clone()
        nearest=(x/scales[:,None]).round().to(torch.int8)
        nearest[1,0]=55
        altered,skipped=floor_only(x,nearest,scales)
        self.assertTrue(torch.equal(scales,original))
        self.assertEqual(skipped,1)
        self.assertEqual(altered[1,0],55)
        self.assertEqual(altered[0].tolist(),[-2,0,-1,1])
        with self.assertRaises(AssertionError):floor_only(x,nearest,scales*0)
        _,files,_=build('q4','qround-test')
        self.assertIn(b'ns=ps',files['qkv17.py'])
    def test_noise_only(self):
        r=load('q4-noise-check17.json')
        self.assertFalse(r['recovery_gate'] or r['full_logits_available'])
        self.assertEqual(len(r['controls']),r['control_count'])
        self.assertEqual(r['exceeded_by_reference'][0],r['exceeded'])
        self.assertTrue(all(v['equal_tokens'] for v in r['controls'].values()))
