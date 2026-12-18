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

    def test_replay_axis_totals_and_shifted_consumer(self):
        from tools.service_validation.qsa_producer_review import v41_axis
        from fault_injection.b3.service_v41_rows import SOURCES
        from fault_injection.b3.service_nonfinite_shared import REPLAY, REPLAY_SHA
        cfg=self.dispatch
        for i,item in enumerate(cfg['readers']):
            item['layer_idx']=i
        cfg['replay']=dict(start=1,window=128,sources={**SOURCES,REPLAY:REPLAY_SHA})
        counts=dict(full_reads=10,compacted_steps=1,compacted_reads=2,
                    full_rows=210,compacted_rows=256,excluded_rows=146)
        rep=self.report
        rep['query_axis']=dict(counts=counts,sample=dict(layer=1,scheduled=201,retained=128,
                              suffixes=[[201,0,128]]))
        rep['physical_rows']=rep['valid_rows']=dict(q0=204,q1=131,index=131)
        self.assertEqual(v41_axis(rep,cfg,{})['counts'],counts)
        with self.assertRaisesRegex(ValueError,'COUNTERS'):
            v41_axis(rep,cfg,dict(compacted_steps=2))
        rep['physical_rows'].update(q1=132,index=130)
        with self.assertRaisesRegex(ValueError,'CLOSURE'):
            v41_axis(rep,cfg,{})
        rep['query_axis']['sample']['suffixes'][0][1]=1
        with self.assertRaisesRegex(ValueError,'SUFFIX'):
            v41_axis(rep,cfg,{})

    def test_empty_runner_call_cannot_replace_missing_read(self):
        from tools.service_validation.qsa_producer_review import expected_axis,query_work
        self.dispatch['replay']=dict(window=128,start=1)
        for i,item in enumerate(self.dispatch['readers']):
            item['layer_idx']=i
        tokens=[5,7,2,1]
        request=dict(tokens=tokens,response=dict(usage=dict(prompt_tokens=201,completion_tokens=4,
                     total_tokens=205),choices=[dict(token_ids=tokens)]))
        work=query_work([request],self.dispatch)
        rep=self.report
        rep.update(steps=5,events={'steps':5},valid_rows=dict(q0=204,q1=131,index=131),
                   query_axis=dict(counts=dict(compacted_steps=1)))
        self.assertEqual(expected_axis(rep,self.dispatch,work)['runner_excess'],1)
        v41_reads(rep,self.dispatch,{},forwards=work['forwards'])
        rep['physical_reads']['q1']=3
        with self.assertRaisesRegex(ValueError,'V41_QUERY_ROUTE'):
            v41_reads(rep,self.dispatch,{},forwards=work['forwards'])
        rep['valid_rows'].update(q0=203,index=132)
        with self.assertRaisesRegex(ValueError,'V41_STEP_EVIDENCE'):
            expected_axis(rep,self.dispatch,work)
        request['response']['usage']['completion_tokens']=5
        with self.assertRaisesRegex(ValueError,'V41_QUERY_TOKENS'):
            query_work([request],self.dispatch)
