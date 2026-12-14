import json,sys,unittest
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from v4_1214 import ROOT,OUT
sys.path.insert(0,str(ROOT))
from dcatpfi_tools.position_products import aliases,Products,same_bytes
from dcatpfi_tools.position_profiles import request,ordered,compare
from coverage_scopes import ART,HW,DEP,REQ


class ProductTest(unittest.TestCase):
    def test_shared(self):
        m=nn.Module()
        m.first=nn.Linear(4,3,bias=False)
        m.second=m.first
        events={}
        self.assertEqual(aliases(m),{'second':'first'})
        mode=Products(m,events,lambda x:list(x.shape))
        x=torch.randn(2,4)
        with mode:
            y=F.linear(x,m.second.weight)
        self.assertTrue(torch.equal(y,m.first(x)))
        mode.consumed(y.clone(),'copy')
        mode.consumed(y[:1],'partial')
        self.assertNotIn('consumer',events['first'])
        mode.consumed(y.view(-1),'all_gather')
        mode.consumed(y,'all_gather')
        self.assertEqual(events['first']['operator'],['aten::mm'])
        self.assertEqual(events['first']['consumer_calls'],1)
        self.assertNotIn('second',events)
        self.assertFalse(same_bytes(y[:,0],y[:,1]))

    def test_foreach_no_activation_hold(self):
        import weakref,gc
        m=nn.Sequential(nn.Linear(4,4,bias=False))
        events={}
        mode=Products(m,events,lambda t:{})
        x=torch.randn(2,4)
        with mode:
            a=m(x)
            ref=weakref.ref(a)
            del a
            gc.collect()
            self.assertIsNone(ref())
            b=m(x)
            torch._foreach_add([b],[x])
        self.assertEqual(events['0']['consumer'],['aten::_foreach_add'])
        self.assertEqual(events['0']['consumer_calls'],1)

    def test_indexer_identity(self):
        from dcatpfi_tools.position_adapter import component_match
        rules=[['indexer_methods','contains','_update_and_compress']]
        facts=dict(modules={'a':dict(features=dict(children=['indexer'])),
                   'a.indexer':dict(features=dict(methods=['_update_and_compress']))},
                   events={'a':dict(calls=4),'a.indexer':dict(calls=4)})
        self.assertTrue(component_match(facts,'a',rules))
        facts['events']['a.indexer']['calls']=3
        self.assertFalse(component_match(facts,'a',rules))
        facts['modules']['b.indexer']=facts['modules'].pop('a.indexer')
        self.assertFalse(component_match(facts,'a',rules))

    def test_tied(self):
        m=nn.Module()
        m.x=nn.Linear(4,3,bias=False)
        m.y=nn.Linear(4,3,bias=False)
        m.y.weight=m.x.weight
        events={}
        with Products(m,events,lambda x:None):
            F.linear(torch.randn(2,4),m.y.weight)
        self.assertEqual(events['x']['calls'],0)
        self.assertIn('ambiguous_weight',events['y'])

    def test_profiles(self):
        def req(k,n=2):return request(k,'demo',max_seqs=n,context=2048)
        self.assertRaises(ValueError,req,'vision')
        self.assertRaises(ValueError,req,'batch',1)
        self.assertEqual(req('random')['body']['temperature'],1)
        self.assertEqual([len(req(k)['body']['prompt']) for k in ('before','edge','cross','long')],[127,128,129,1184])
        self.assertEqual(req('batch')['expected'],2)
        self.assertEqual(ordered(dict(choices=[dict(index=1),dict(index=0)]),2)[0]['index'],0)
        self.assertRaises(ValueError,ordered,dict(choices=[dict(index=0),dict(index=0)]),2)
        self.assertEqual(compare(1,2,1,2)['verdict'],'UNSTABLE_BASELINE')
        self.assertEqual(compare(1,1,2,1)['verdict'],'OBSERVATION_DRIFT')

    def test_row23_trace(self):
        x=torch.randn(2,4,dtype=torch.bfloat16)
        m=nn.Sequential(nn.Linear(4,4,bias=False)).bfloat16()
        events={}
        with Products(m,events,lambda t:dict(dtype=str(t.dtype).split('.')[-1])):
            result=m(x)+x
        self.assertTrue(torch.equal(result,m(x)+x))
        self.assertEqual(events['0']['consumer'],['aten::add'])
        from dcatpfi_tools.position_adapter import matches
        rule=json.loads((OUT/'development-rules.json').read_bytes())['b3.row23.nonfinite_projection']
        self.assertTrue(matches({'features':{}},events['0'],rule))
        events={}
        with Products(m,events,lambda t:{}):
            m(x).clone()+x
        self.assertNotIn('consumer',events['0'])

    def test_historical_snapshot(self):
        from receipts14 import summarize
        snapshot=json.loads((OUT/'entry-regression/capability-records.json').read_bytes())
        found,_=summarize(snapshot)
        sheet=json.loads((OUT/'matrix41.json').read_bytes())
        for s in ('v4','v41'):
            self.assertEqual([r['row'] for r in sheet['rows'] if any((s,n) in found for n in r['variants'])],
                             [7,9,10,11,12,18,19,30,31,37,38])
        target=next(t for r in snapshot['records'] if r['mechanism']=='b3.row12.vocabulary_collapse' for t in r['attempts'])
        target['workers'][1]['non_owner']=False
        self.assertEqual(len(summarize(snapshot)[0]),len(found)-1)

    def test_preserved_across_configurations(self):
        from receipts14 import coverage
        snapshot=json.loads((OUT/'entry-regression/capability-records.json').read_bytes())
        mapping={k:r['row'] for r in json.loads((OUT/'matrix41.json').read_bytes())['rows'] for k in r['variants']}
        newer=json.loads((OUT/'local-trials/dcat-blue-1214-v4-projection-r2.json').read_bytes())
        active=dict(slots={'v4':'c'*64},records=[])
        exact,union=coverage(active,snapshot,[('test-only',newer)],mapping)
        self.assertIn(('v4','b3.row23.nonfinite_projection'),union)
        self.assertIn(('v4','b3.row10.scale_overestimate'),union)
        self.assertEqual(exact['v4@'+newer['identity']]['rows'],[23])
        newer['history']['inject'][1]['reads']=0
        with self.assertRaises(AssertionError):
            coverage(active,snapshot,[('incomplete',newer)],mapping)
        self.assertNotIn(23,exact['v4@'+snapshot['slots']['v4']]['rows'])

    def test_scope(self):
        sheet=json.loads((OUT/'matrix41.json').read_bytes())
        self.assertEqual(len(sheet['rows']),41)
        for r in sheet['rows']:
            for m,c in r['models'].items():
                for p,d in c['per_platform'].items():
                    self.assertEqual(not d['in_scope'],d['exclusion'] in (ART,HW))
                    if not d['in_scope']:self.assertTrue(d['basis'])
                if r['row'] in (16,17,32):
                    self.assertEqual(c['condition'],dict(q38=REQ,q4=DEP,v4=ART,v41=DEP)[m])
                if m=='v41' and r['row']==40:
                    self.assertEqual([p for p,d in c['per_platform'].items() if d['packed_kv']['in_scope']],['A5'])
                if r['row']==20:self.assertTrue(c['denominator'])
        self.assertEqual(sheet['summary']['v41']['denominator'],33)

if __name__=='__main__':unittest.main()
