"""Exercise the installed V2 scheduling and operator wrappers on CPU frames."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import numpy as np
import torch

from fault_injection.b3.service_projection_binding import BoundInventory
from fault_injection.b3.service_projection_dispatch import BoundDispatch,selection
from fault_injection.b3.service_qsa_production import QsaProduction
from test_projection_manifest import model_fixture
from test_projection_events import dq,qmm


class Scheme:
    act_quant_type=torch.int8

    def __init__(self,ops):
        self.ops=ops

    def prepare_input_for_overlap(self,layer,x):
        return self.ops.npu_dynamic_quant(x,dst_type=self.act_quant_type)

    def apply(self,layer,x):
        if isinstance(x,torch.Tensor):
            x=self.ops.npu_dynamic_quant(x,dst_type=self.act_quant_type)
        return self.ops.npu_quant_matmul(x[0],layer.weight,layer.weight_scale,pertoken_scale=x[1])


class Fixture:
    def __init__(self, fused):
        self.fused=fused
        self.results=[]
        self.calls=[]
        def quant(x,*,dst_type):
            assert dst_type==torch.int8
            return dq(x.float())
        def matmul(*a,**kw):
            self.calls.append((len(a[0]),a[0].data_ptr()))
            return qmm(*a,**kw)
        self.ops=NS(npu_dynamic_quant=quant,npu_quant_matmul=matmul)
        self.runner,self.identity,digest,spec=model_fixture('q4',fused)
        self.runner.req_states=NS(req_id_to_index={'first':0,'second':1})
        self.runner.prepare_inputs=self.prepare
        self.runner.execute_model=self.execute
        self.shared=True
        self.drop=False
        self.bad=False
        self.layers=[]
        for index in (3,7):
            obj=self.runner.model.language_model.model.layers[index].self_attn
            group=[obj.qkv_proj]
            if not fused:
                group.append(obj.indexer.index_qk_proj)
            self.layers.append(group)
            for module in group:
                module.quant_method.quant_method=Scheme(self.ops)
        self.cache=BoundInventory(self.runner,self.identity,1,digest,spec)
        args=(self.cache,self.runner,self.identity,1,'b3.row10.batch_scale_crowding')
        filt=dict(layers=[3,7],module_glob='*.self_attn.*')
        self.plan=selection(*args,**filt)
        self.dispatch=BoundDispatch(*args,self.plan.ticket,**filt,measure=True)
        self.hooks=QsaProduction(self.dispatch,self.ops)

    def prepare(self,batch):
        n=batch.length
        return NS(req_ids=['first','second'],idx_mapping_np=np.array([0,1]),num_reqs=2,
                  num_tokens=n,num_draft_tokens=0,num_scheduled_tokens=np.array([n-1,1]),
                  query_start_loc_np=np.array([0,n-1,n]))

    def execute(self,batch):
        self.runner.prepare_inputs(batch)
        for group in self.layers:
            x=torch.ones((batch.length+1,2),dtype=torch.bfloat16)
            x[batch.length-1,0]=32
            x[-1]=1024
            prepared=None
            if self.shared and not self.fused:
                prepared=group[0].quant_method.quant_method.prepare_input_for_overlap(group[0],x)
            for k,projection in enumerate(group):
                if k and self.drop:
                    continue
                n=batch.length if k else len(x)
                inp=x[:n] if prepared is None else tuple(t[:n] for t in prepared)
                if k and self.bad:
                    inp=inp[0].clone(),inp[1]
                out=projection.quant_method.quant_method.apply(projection,inp)
                self.results.append(out)
        return self.results[-1]

    def run(self,n):
        return self.runner.execute_model(NS(length=n,num_scheduled_tokens={'first':n-1,'second':1}))


class Integration(unittest.TestCase):
    def setUp(self):
        stream=patch('fault_injection.b3.service_qsa_production._stream',return_value=1)
        stream.start()
        self.addCleanup(stream.stop)

    def test_one_wrapper_set_for_both_layers_and_all_steps(self):
        for fused in (True,False):
            rig=Fixture(fused)
            baseline=rig.run(254)
            rig.calls.clear()
            orig=rig.ops.npu_dynamic_quant
            rig.hooks.attach()
            try:
                with self.assertRaisesRegex(ValueError,'ATTACHED'):
                    rig.hooks.attach()
                for rows in (254,255,256,2):
                    rig.shared=rows!=256
                    out=rig.run(rows)
                    self.assertFalse(torch.equal(out[0],baseline[0]))
            finally:
                rig.hooks.detach()
            self.assertIs(rig.ops.npu_dynamic_quant,orig)
            report=rig.hooks.report()
            self.assertTrue(report['idle'])
            self.assertEqual(report['events']['readers'],8 if fused else 16)
            self.assertEqual(report['events']['producers'],8 if fused else 10)
            self.assertEqual(len(rig.calls),8 if fused else 16)
            if not fused:
                self.assertEqual(rig.calls[0],(255,rig.calls[1][1]))
                self.assertEqual(rig.calls[1][0],254)
            self.assertTrue(torch.equal(rig.run(254),baseline))
            self.assertEqual(rig.cache.view(rig.runner,rig.identity,1,layers=[3,7],
                                module_glob='*.self_attn.*')['binding'],rig.plan.binding)

    def test_lost_read_or_different_code_is_not_a_partial_pass(self):
        for issue in ('bad','drop'):
            rig=Fixture(False)
            setattr(rig,issue,True)
            rig.hooks.attach()
            with self.assertRaisesRegex(ValueError,'READER_PAIR|UNCONSUMED'):
                rig.run(17)
            rig.hooks.detach()
            self.assertEqual(len(rig.calls),1 if issue=='bad' else 2)
            info=rig.hooks.report()
            self.assertTrue(info['idle'])
            self.assertEqual(info['events']['failed'],1)
            self.assertFalse(info['physical_reads'])

    def test_replaced_tensor_and_cached_method_fail_closed(self):
        rig=Fixture(False)
        rig.hooks.attach()
        obj=rig.layers[-1][0]
        obj.weight=obj.weight.clone()
        with self.assertRaisesRegex(ValueError,'STALE_STORAGE'):
            rig.run(4)
        rig.hooks.detach()
        self.assertFalse(rig.calls)

    def test_deployment_and_dispatch_invalidated_before_next_production(self):
        for issue,reason in [('model_source','GENERATION_DRIFT'),('fusion','STALE_FUSION'),
                             ('forward','STALE_METHOD'),('outer','STALE_METHOD')]:
            with self.subTest(issue=issue):
                rig=Fixture(False)
                rig.hooks.attach()
                rig.run(3)
                rig.calls.clear()
                target=rig.layers[0][0]
                if issue=='model_source':
                    rig.runner.vllm_config.model_config.model='other'
                elif issue=='fusion':
                    attn=rig.runner.model.language_model.model.layers[3].self_attn
                    attn.fuse_indexer_projection=True
                    attn.main_qkv_size=1
                    attn.index_qk_size=1
                    del attn.indexer.index_qk_proj
                elif issue=='forward':
                    target.forward=lambda x:x
                else:
                    target.quant_method.apply=lambda *a:None
                try:
                    with self.assertRaisesRegex(ValueError,reason):
                        rig.run(3)
                finally:
                    rig.hooks.detach()
                self.assertFalse(rig.calls)
                self.assertEqual(rig.dispatch.report()['events']['failed'],1)
