"""Independent checks for real query routes and per-reader counter closure."""
from copy import deepcopy
import unittest

from tools.service_validation.qsa_producer_review import v41_reads


class Routes(unittest.TestCase):
    def setUp(self):
        self.dispatch=dict(readers=[
            dict(weight='q0',is_index_source=False,main_route='cv_module'),
            dict(weight='q1',index_weight='index',is_index_source=True,main_route='cv_quantize_matmul')])
        direct=dict(module=4,quantize=0,matmul=0)
        self.report=dict(steps=4,physical_reads=dict(q0=4,q1=4,index=4),routes={'local':12},
                         producer_members={'1':12},cv_fallbacks={'q0':2},
                         actual_routes=dict(q0=direct,index=direct,q1=dict(module=1,quantize=3,matmul=3)))

    def test_split_and_nested(self):
        result=v41_reads(self.report,self.dispatch,{})
        self.assertEqual(result['q0'],dict(module=2,cv_module=2,cv_quantize_matmul=0))
        self.assertEqual(result['q1'],dict(module=1,cv_module=0,cv_quantize_matmul=3))
        self.assertEqual(result['index']['module'],4)
        self.report['cv_fallbacks']['q0']=3
        with self.assertRaisesRegex(ValueError,'REGRESSION'):
            v41_reads(self.report,self.dispatch,result)

    def test_duplicated_read_wrong_owner_or_missing_step(self):
        for path,key,value in [('q0','matmul',1),('q1','quantize',1),('index','module',3)]:
            bad=deepcopy(self.report)
            bad['actual_routes'][path][key]=value
            with self.assertRaisesRegex(ValueError,'V41_QUERY_ROUTE'):
                v41_reads(bad,self.dispatch,{})
        self.report['producer_members']={'2':12}
        with self.assertRaisesRegex(ValueError,'DOMAIN'):
            v41_reads(self.report,self.dispatch,{})
