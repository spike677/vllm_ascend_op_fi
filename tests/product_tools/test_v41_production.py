"""CPU reference frames for the V1 per-step producer and both real entry shapes."""
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

from fault_injection.b3.service_projection_binding import BoundInventory
from fault_injection.b3.service_projection_dispatch import BoundDispatch,selection
from fault_injection.b3.service_v41_links import AttentionLinks
from fault_injection.b3.service_v41_production import V41Production
from test_v41_links import fixture
from test_projection_manifest import release
from test_projection_events import dq


class Dynamic:
    act_quant_type=torch.int8

    def __init__(self,ops):
        self.ops=ops

    def apply(self,layer,x):
        q,s=self.ops.npu_dynamic_quant(x,dst_type=self.act_quant_type)
        return self.ops.npu_quant_matmul(q,layer.weight,layer.weight_scale,pertoken_scale=s)


class Run:
    def __init__(self,name='b3.row10.batch_scale_crowding',*,overlap=True,comm=False,full=False):
        r,self.identity,original,layers=fixture(overlap,dummy=not full)
        self.runner=r
        self.layers=layers
        cfg=r.vllm_config
        cfg.model_config.enforce_eager=True
        cfg.parallel_config=NS(pipeline_parallel_size=1,data_parallel_size=1,
                               enable_dbo=False,prefill_context_parallel_size=1)
        cfg.speculative_config=cfg.lora_config=cfg.kv_transfer_config=None
        r.dcp_size,r.use_dcp=1,False
        r.input_batch=NS(num_reqs=2,req_ids=['first','next'],req_id_to_index={'first':0,'next':1})
        r.num_scheduled_tokens=NS(np=np.array([2,1]))
        r.req_indices=NS(np=np.array([0,0,1]))
        r.query_start_loc=NS(np=np.array([0,2,3]))
        r._prepare_inputs=lambda schedule,counts:(None,None,3)
        r.execute_model=self.execute
        self.input=torch.tensor([[1.,-2.],[8.,1.],[64.,-4.]]).repeat(1,original.geometry['q_lora_rank']//2)
        self.rows=3
        self.stream=3
        self.extra=self.fail=self.skip=self.stale=False
        self.received=[]
        self.raw=[]
        self.ops=NS(npu_dynamic_quant=self.quant,npu_quant_matmul=self.read)
        self.use_cv=overlap and not comm
        self.comm=comm
        for layer in layers:
            a=layer.self_attn
            cv=a.dsa_attn.dsa_attn.impl.cv_wq_b
            cv._has_communication=comm
            cv.quantize=lambda x:self.ops.npu_dynamic_quant(x)
            cv.matmul=lambda q,s,a=a:self.ops.npu_quant_matmul(
                q,a.wq_b.weight,a.wq_b.weight_scale,pertoken_scale=s,bias=None)
            if comm:
                cv.matmul=lambda x,s=None,m=a.wq_b:m.quant_method.quant_method.apply(m,x)
            for m in ([a.wq_b,a.indexer.wq_b] if a.indexer else [a.wq_b]):
                m.quant_method.quant_method=Dynamic(self.ops)
                m.weight_scale=torch.ones(m.weight.shape[1],dtype=torch.bfloat16)
                m.weight_scale_fp32=m.weight_scale.float()
        digest,doc=release()
        spec=doc['models']['v41'] if full else doc['development']['v41_dummy']
        epoch=self.identity['boot']
        self.cache=BoundInventory(r,self.identity,epoch,digest,spec)
        self.links=AttentionLinks(self.cache,r,self.identity)
        args=self.cache,r,self.identity,epoch,name
        rules={'module_glob':'*.self_attn.*'}
        scope=selection(*args,**rules)
        at=lambda:self.stream
        self.dispatch=BoundDispatch(*args,scope.ticket,**rules,measure=True,current_stream=at)
        self.hooks=V41Production(self.dispatch,self.links,self.ops,stream=at)

    def quant(self,x,dst_type=torch.int8):
        q,s=dq(x)
        self.raw.append((q,s))
        return q,s

    def read(self,q,w,scale,*,pertoken_scale,bias=None):
        self.received.append((q.clone(),pertoken_scale.clone()))
        if self.fail:
            raise RuntimeError('OP_EXIT')
        return torch.zeros(len(q),w.shape[1],dtype=torch.bfloat16)

    def execute(self,schedule):
        self.runner._prepare_inputs(schedule,self.runner.num_scheduled_tokens.np)
        x=self.input[:self.rows]
        for layer in self.layers:
            a=layer.self_attn
            m=a.wq_b
            if self.use_cv:
                cv=a.dsa_attn.dsa_attn.impl.cv_wq_b
                q,s=cv.quantize(x)
                if self.skip:
                    return
                cv.matmul(q,s)
                if self.extra:
                    cv.matmul(q,s)
            elif self.comm:
                a.dsa_attn.dsa_attn.impl.cv_wq_b.matmul(x)
            else:
                m.quant_method.quant_method.apply(m,x)
            if a.indexer:
                m=a.indexer.wq_b
                m.quant_method.quant_method.apply(m,x.clone() if self.stale else x)

    def run(self):
        self.runner.execute_model(NS(scheduled_spec_decode_tokens={},
            num_scheduled_tokens={'next':1,'first':2},total_num_scheduled_tokens=3))


class TestInstalledQueries(unittest.TestCase):
    def test_live_dispatch_and_reader_fanout(self):
        t=Run()
        t.hooks.attach()
        t.run()
        t.use_cv=False
        t.run()
        t.hooks.detach()
        report=t.hooks.report()
        self.assertTrue(report['idle'])
        self.assertEqual(report['events']['readers'],12)
        self.assertEqual(report['events']['closed_producers'],12)
        self.assertEqual(len(t.received),12)
        for path,counts in report['actual_routes'].items():
            cv=int('.indexer.' not in path)
            self.assertEqual(counts,dict(module=2-cv,matmul=cv,quantize=cv))
        for q,s in t.received:
            self.assertTrue(torch.equal(s,s.max().expand_as(s)))
        self.assertEqual(t.links.view(t.runner,t.identity)['unresolved'],{})

    def test_unconsumed_duplicate_mismatch_and_shard(self):
        for key,value,reason in (('skip',True,'UNCONSUMED'),('extra',True,'V41_ALREADY_CONSUMED'),
                                 ('rows',2,'V1_LOCAL_MAP'),('stale',True,'V41_INDEX_INPUT')):
            with self.subTest(key=key):
                t=Run()
                setattr(t,key,value)
                t.hooks.attach()
                with self.assertRaisesRegex(ValueError,reason):
                    t.run()
                t.hooks.detach()
                self.assertTrue(t.hooks.report()['idle'])
                self.assertEqual(t.dispatch.events['failed'],1)
                self.assertNotIn('steps',t.dispatch.events)
                self.assertIsNotNone(t.dispatch.failure)
                if key=='rows':
                    self.assertFalse(t.received or t.raw)

    def test_borrowed_codes_restore_after_failed_read(self):
        for fail in (False,True):
            t=Run('b3.row20.input_buffer_swap')
            t.hooks.attach()
            t.fail=fail
            if fail:
                with self.assertRaisesRegex(RuntimeError,'OP_EXIT'):
                    t.run()
                self.assertEqual(len(t.received),1)
            else:
                t.run()
                self.assertEqual(t.dispatch.events['restored_rows'],6)
            t.hooks.detach()
            self.assertTrue(t.hooks.report()['idle'])
            q,s=dq(t.input)
            for (x,y),(real,rows) in zip(t.received,t.raw,strict=True):
                self.assertTrue(torch.equal(real,q) and torch.equal(rows,s))
                self.assertTrue(torch.equal(x,q[[0,0,2]]) and torch.equal(y,s))

    def test_module_fallback_keeps_the_producer_scale(self):
        for overlap,comm in ((False,False),(True,True)):
            t=Run('b3.row31.scale_transfer_corruption',overlap=overlap,comm=comm)
            t.hooks.attach()
            t.run()
            t.hooks.detach()
            self.assertEqual(t.dispatch.events['scaled_rows'],18)
            self.assertEqual(sum(t.hooks.report()['cv_fallbacks'].values()),4 if comm else 0)
            self.assertTrue(all(x['module']==1 and not x['quantize'] and not x['matmul']
                                for x in t.hooks.report()['actual_routes'].values()))
            for (x,y),(q,s) in zip(t.received,t.raw,strict=True):
                self.assertTrue(torch.equal(x,q) and torch.equal(y,s/256))

    def test_stale_cv_or_topology_cannot_start_production(self):
        for k in ('cv','cache','boot','operator'):
            t=Run()
            a=t.layers[1].self_attn
            t.hooks.attach()
            if k=='cv':
                a.dsa_attn.dsa_attn.impl.cv_wq_b._has_communication=True
            elif k=='cache':
                a.shared_state.candidates=a.shared_state.candidates.clone()
            elif k=='boot':
                t.identity['boot']='rebooted'
            else:
                a.indexer.project_query=lambda x:x
            with self.assertRaises(ValueError):
                t.run()
            t.hooks.detach()
            self.assertFalse(t.received or t.raw)

    def test_full_declared_query_and_late_candidate_paths(self):
        t=Run('b3.row10.scale_overestimate',full=True)
        t.hooks.attach()
        t.run()
        t.hooks.detach()
        out=t.hooks.report()
        self.assertEqual(len(out['physical_reads']),48)
        self.assertFalse(out['unobserved'])
        self.assertEqual({i for role,i in t.hooks.paths if role=='index_query'},
                         {2,8,14,20,24,28,32,36})
        self.assertEqual(sum(x['module'] for x in out['actual_routes'].values()),8)
        self.assertEqual(sum(x['matmul'] for x in out['actual_routes'].values()),40)
        self.assertTrue(all(x==3 for x in out['valid_rows'].values()))
