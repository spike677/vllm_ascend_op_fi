from copy import deepcopy
import unittest

from multi_review22 import SHARED, runs_match, waves


def shared():
    seq=[]
    for n in (1,1,2,3,8):
        seq.append(dict(requests=n,observed_max=n,histogram={str(n)+'-multi':2},
                        attempts=2,consumed=2,hits=2*int(n>1),skips=2*int(n==1),failed=0,
                        membership='group'+str(n)))
    return dict(public=SHARED,ranks=[dict(rank=k,waves=deepcopy(seq)) for k in range(2)])


class Multi(unittest.TestCase):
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
