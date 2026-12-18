"""Offline counterexamples for whole-expert readback and DP accounting."""
import unittest
import numpy as np

from fault_injection.b3.service_expert_ownership import Placement
from tools.service_validation.ep_checkpoint import projection
from tools.service_validation.ep_scale_review import count_routes, last_read


class Split(unittest.TestCase):
    def test_gate_and_up_not_one_scale(self):
        gate=np.array([2,8,4,5],dtype='<f4')
        up=np.array([3,1,2,5],dtype='<f4')
        maxima,words=projection((gate,up),64)
        self.assertEqual(np.frombuffer(maxima,dtype='<f4').tolist(),[8,5])
        changed=np.frombuffer(words,dtype='<i8')
        self.assertEqual(changed.astype('<u4').view('<f4').tolist(),[512]*4+[320]*4)
        self.assertTrue(np.all((changed >> 32)==0))
        with self.assertRaises(ValueError):
            projection((gate,np.full_like(gate,np.inf)),64)

    def test_order_is_not_rank_or_local_work(self):
        table=Placement.contiguous(epoch='test',members=[7,3],experts=4)
        def source(count,dummy):
            return {'records':[dict(extent=2,frame=dict(counts=[count],dummy=dummy),
                                    ids=[[3,2],[0,1],[2,0],[2,1]])]}
        a,b=source(1,True),source(2,False)
        group=(3,7)
        tokens,traffic,idle,seen=count_routes([a,b],group,table,2)
        self.assertEqual(tokens,{1:2})
        self.assertEqual(traffic,{(1,3):2,(1,7):2})
        self.assertEqual([idle[r] for r in group],[2,0])
        self.assertEqual(seen,{3:{2},7:{0,1}})
        a['records'][0]['ids'][2].reverse()
        with self.assertRaisesRegex(ValueError,'EP_SELECTION'):
            count_routes([a,b],group,table,2)

    def test_placeholder_cannot_repair_missing_fanout(self):
        table=Placement.contiguous(epoch='test',members=[3,4],experts=2)
        row={'records':[dict(extent=1,frame=dict(counts=[1],dummy=False),ids=[[0,1],[1,1]])]}
        with self.assertRaisesRegex(ValueError,'EP_FANOUT'):
            count_routes([row,row],(3,4),table,2)

class Tail(unittest.TestCase):
    def setUp(self):
        from copy import deepcopy
        from test_snapshot_ownership import GatherReceipts
        fixture=GatherReceipts()
        fixture.setUp()
        self.args=((7,4),fixture.table,1)
        self.start=fixture.run_join(deepcopy(fixture.reports))
        self.replay=fixture.run_join
        self.raw=fixture.reports
        for r in self.raw:
            r.update(steps=2,completed_steps=2)
            tail=deepcopy(r['records'][0])
            tail['frame']['dummy']=True
            tail['step']=2
            r['records'].append(tail)

    def test_empty_suffix(self):
        self.assertEqual(last_read(self.start,self.start,*self.args),0)
        self.assertEqual(last_read(self.start,self.replay(self.raw),*self.args),1)

    def test_one_active_origin_invalidates_both(self):
        self.raw[0]['records'][-1]['frame']['dummy']=False
        with self.assertRaisesRegex(ValueError,'EP_LAST_READ'):
            last_read(self.start,self.replay(self.raw),*self.args)

    def test_changed_prefix(self):
        self.raw[1]['records'][0]['frame']['requests']=['replaced']
        with self.assertRaisesRegex(ValueError,'EP_LAST_READ'):
            last_read(self.start,self.replay(self.raw),*self.args)

    def test_missing_or_altered_receipt(self):
        from copy import deepcopy
        good=self.replay(self.raw)
        with self.assertRaisesRegex(ValueError,'EP_LAST_GROUP'):
            last_read(self.start,good[:1],*self.args)
        for key,value in [('readers',0),('orders_sha256','x'),('nonbusiness_exceptions',{})]:
            bad=deepcopy(good)
            bad[1][key]=value
            with self.assertRaisesRegex(ValueError,'EP_LAST_JOIN'):
                last_read(self.start,bad,*self.args)
        self.start[0]['ticket']='a'
        good[0]['ticket']='b'
        with self.assertRaisesRegex(ValueError,'EP_LAST_STATE'):
            last_read(self.start,good,*self.args)
