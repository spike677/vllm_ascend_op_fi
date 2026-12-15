from copy import deepcopy
import unittest

from multi_review22 import SHARED, bind_review, runs_match, waves
from service_load_review20 import verify_disabled


def shared():
    seq=[]
    for n in (1,1,2,3,8):
        seq.append(dict(requests=n,observed_max=n,histogram={str(n)+'-multi':2},
                        attempts=2,consumed=2,hits=2*int(n>1),skips=2*int(n==1),failed=0,
                        membership='group'+str(n)))
    return dict(public=SHARED,ranks=[dict(rank=k,waves=deepcopy(seq)) for k in range(2)])


class Multi(unittest.TestCase):
    def test_no_cache_control_only(self):
        identity=[dict(rank=r,profile='v41-tp2-ep2',capacity=8,tp=[0,1],ep=[0,1],
                       async_scheduling=False,prefix=False) for r in (0,1)]
        stages=[[{'cached':v} for v in (0,None,None)] for _ in range(3)]
        proof=verify_disabled(stages,identity)
        self.assertFalse(proof['invalidation_tested'])
        self.assertFalse(proof['hit_tested'])
        for invalid in ([],identity[:1],[identity[0],dict(identity[1],prefix=True)]):
            with self.assertRaisesRegex(ValueError,'MICRO_CONFIG'):
                verify_disabled(stages,invalid)
        stages[2][1]['cached']=128
        with self.assertRaisesRegex(ValueError,'UNEXPECTED_PREFIX_HIT'):
            verify_disabled(stages,identity)

    def test_actual_batch(self):
        item=shared()
        for r in item['ranks']:
            r['waves'][-1].update(histogram={'2-multi':1,'6-multi':1},observed_max=6)
        w=waves(item)
        self.assertEqual(w[-1]['requests'],8)
        self.assertEqual(w[-1]['max_actual'],6)
        for r in item['ranks']:
            r['waves'][1].update(hits=1,skips=1)
        with self.assertRaisesRegex(ValueError,'SHARING_OUTSIDE_BATCH'):
            waves(item)

    def test_rank_or_shape(self):
        for tag,key,delta in [('WAVE_SIZE',4,{'histogram':{'9-multi':2}}),
                              ('WAVE_COUNTS',0,{'consumed':1}),('REQUEST_SHAPE',2,{'requests':1})]:
            item=shared()
            for r in item['ranks']:
                r['waves'][key].update(delta)
            with self.assertRaisesRegex(ValueError,tag):
                waves(item)
        item=shared()
        item['ranks'][0]['waves'][2]['membership']='other'
        with self.assertRaisesRegex(ValueError,'RANK_DIFFERENCE'):
            waves(item)

    def test_fresh_review_binds_only_measured_rows(self):
        spec=dict(public=SHARED,row=10,calculation_reuse=False,mechanism_reference=None,routes=['cfe','dcat'])
        obs=dict(public=SHARED,row=10,formal={'cfe':True,'dcat':True},independent_measurement=True,recovery=True)
        human={('v41',SHARED):dict(row='10',level='部分机理一致',evidence_sha256='one')}
        a=dict(spec)
        self.assertEqual(bind_review([a],[obs],human,'one'),[SHARED])
        self.assertEqual(a['mechanism'],'部分机理一致')
        self.assertFalse(a['calculation_reuse'])
        for field in ['independent_measurement','recovery']:
            with self.assertRaisesRegex(ValueError,'UNPROVEN_MECHANISM'):
                bind_review([dict(spec)],[dict(obs,**{field:False})],human,'one')
        with self.assertRaisesRegex(ValueError,'MANUAL_BINDING'):
            bind_review([spec],[obs],human,'two')
        with self.assertRaisesRegex(ValueError,'CROSS_CAPACITY_REUSE'):
            bind_review([dict(spec,calculation_reuse=True)],[obs],human,'one')
        with self.assertRaisesRegex(ValueError,'MANUAL_SET'):
            bind_review([spec],[obs],{},'one')

    def test_measurement_attribution(self):
        run=dict(group=dict(deployment={'wheel':'installed'},deployment_sha256='deployment',
                            ranks=[0,1],group_sha256='process1',archive='a'),
                 targets={'projection':1},parsed={'role':'index'})
        test=deepcopy(run)
        test['group'].update(group_sha256='process2',archive='b')
        runs_match(run,test)
        for key,value in [('archive','a'),('ranks',[0]),('deployment',{'wheel':'unrelated'}),
                          ('deployment_sha256','other'),('group_sha256','process1')]:
            with self.assertRaisesRegex(ValueError,'MIXED_DEPLOYMENTS'):
                runs_match(run,dict(test,group=dict(test['group'],**{key:value})))
        with self.assertRaisesRegex(ValueError,'SELECTION_CHANGE'):
            runs_match(run,dict(test,targets={'projection':2}))
