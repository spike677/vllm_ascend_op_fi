"""Shared TP split, true argument edges and exact restoration on CPU tensors."""
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import os
import sys

import torch

from dcatpfi_tools import service_dedicated_worker as worker
from fault_injection.b3 import service_shared_prebound as s, service_shared_reference as ref
from fault_injection.b3.service_projection_binding import BoundInventory
from fault_injection.b3.service_projection_snapshots import check_group
from fault_injection.b3.service_v41_links import AttentionLinks
from test_projection_manifest import release
from test_projection_snapshots import local_step, stamp
from test_v41_prebound import configured, AscendW8A8DynamicLinearMethod


class Control:
    def __init__(self,layer,cfg,ops):
        self.layer,self.moe_config,self.ops=layer,cfg,ops
        self.situ_activation=None

    def parallel_mode(self):
        return NS(name='TENSOR_PARALLEL')

    def _select_mlp_path(self):
        return NS(name=s.A8)

    def _prepare_execution_input(self,x):
        return x,None

    def _prepare_gate_up_input(self,x):
        return x.to(torch.int8),torch.ones(len(x))

    def _run_a8_int_mlp(self,x):
        g,d=self.layer.gate_up_proj,self.layer.down_proj
        q,scale=self._prepare_gate_up_input(x)
        y=self.ops.npu_quant_matmul(q,g.weight,g.weight_scale,pertoken_scale=None,output_dtype=torch.int32)
        q,scale=torch.ops._C_ascend.npu_dequant_swiglu_quant(
            x=y,weight_scale=g.weight_scale_fp32,activation_scale=scale,activate_left=True,
            quant_mode=1,swiglu_mode=1)
        return self.ops.npu_quant_matmul(q,d.weight,d.weight_scale,pertoken_scale=scale,
                                        output_dtype=torch.bfloat16)

    def enqueue_gate_up_after_router(self):
        pass

    def forward(self,x):
        x,_=self._prepare_execution_input(x)
        return self._run_a8_int_mlp(x)


class Expert(torch.nn.Module):
    def __init__(self,control):
        super().__init__()
        self.ascend_shared_experts=control
        self.moe_config=control.moe_config

    def _maybe_reduce_shared_expert_output(self,y):
        return y

    def forward(self,x):
        y=self.ascend_shared_experts.forward(x)
        z=self._maybe_reduce_shared_expert_output(y)
        return torch._foreach_add([z],[x])[0]


def sim(rank,capacity=1):
    a=configured(rank,capacity)
    cfg=a.runner.vllm_config.model_config.hf_text_config
    cfg.moe_intermediate_size=6
    group=NS(tp_group=NS(ranks=[0,1],world_size=2,rank_in_group=rank),is_sequence_parallel=False)
    hidden=cfg.hidden_size
    for i,layer in enumerate(a.layers):
        layer.layer_idx=i
        layer.use_sequence_parallel=layer.mlp.is_sequence_parallel=False
        shared=layer.mlp.shared_experts
        shared.gate_up_proj.output_partition_sizes=[3,3]
        shared.down_proj.input_size_per_partition=3
        for m,h,w in [(shared.gate_up_proj,hidden,6),(shared.down_proj,3,hidden)]:
            m.weight=torch.full((h,w),i+rank+1,dtype=torch.int8)
            m.weight_scale=torch.ones(w,dtype=torch.bfloat16)
            m.weight_scale_fp32=m.weight_scale.float()
            m.quant_method.quant_method=AscendW8A8DynamicLinearMethod(a.ops)
        layer.mlp.experts=Expert(Control(shared,group,a.ops))
    def matmul(q,w,k,*,pertoken_scale,output_dtype):
        return torch.ones((len(q),w.shape[1]),dtype=output_dtype)
    def run(schedule):
        a.runner._prepare_inputs(schedule,a.runner.num_scheduled_tokens.np)
        x=torch.zeros(3,hidden,dtype=torch.bfloat16)
        for layer in a.layers:
            x=layer.mlp.experts.forward(x)
        return x
    a.ops.npu_quant_matmul=matmul
    a.runner.execute_model=run
    a.schedule=NS(scheduled_spec_decode_tokens={},total_num_scheduled_tokens=3,num_scheduled_tokens={'first':2,'next':1})
    digest,doc=release()
    a.cache=BoundInventory(a.runner,a.identity,a.identity['boot'],digest,doc['development']['v41_dummy'])
    a.links=AttentionLinks(a.cache,a.runner,a.identity)
    if capacity==1:
        a.inv=s.Inventory(a.runner,a.identity,a.cache,a.ops,names=s.PERSISTENT,links=a.links)
    return a


class SharedLease(TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules,{ref.SHARED:NS(AscendSharedExperts=Control),
                                                   ref.MOE:NS(AscendMoERunner=Expert)}))
        def digest(m):
            return ref.SHARED_HASH['v41'] if m is sys.modules[ref.SHARED] else ref.SOURCES['v41'][ref.MOE]
        stack.enter_context(patch.object(ref,'_digest',digest))
        stack.enter_context(patch.object(ref,'stream',lambda:9))
        def swiglu(**kw):
            return torch.ones(len(kw['x']),3,dtype=torch.int8),torch.ones(len(kw['x']))
        stack.enter_context(patch.object(torch.ops._C_ascend,'npu_dequant_swiglu_quant',swiglu,create=True))
        stack.enter_context(patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-v41-1x2',
                                       DCAT_DEDICATED_TASK='v41-shared-snapshots'))

    def test_layout_and_exact_readers(self):
        self.assertIs(worker.projection_adapter(),s)
        self.assertEqual(worker.scope(),s.PERSISTENT)
        peers=[sim(0),sim(1)]
        for name in s.PERSISTENT:
            sites=[a.inv.targets[name].facts for a in peers]
            s.verify_group(sites,[0,1])
            broken=deepcopy(sites)
            broken[1]['ownership']=broken[0]['ownership']
            with self.assertRaisesRegex(ValueError,'SHARED_GROUP_SHARD'):
                s.verify_group(broken,[0,1])
            prepared=[]
            written=[]
            for i,a in enumerate(peers):
                b=s.ProducerBinding(a.runner,a.inv.targets[name],a.ops)
                initial=local_step(b,'drained',stamp(),name)
                prepared.append(dict(initial,rank=i))
                installed=local_step(b,'applied',stamp(),name)
                written.append(dict(installed,rank=i))
                self.assertTrue(b.matches())
                try:
                    for step in [1,2]:
                        a.runner.execute_model(a.schedule)
                        reply=b.snapshot()
                        self.assertIsNone(reply['first_failure'])
                        self.assertEqual(reply['events']['joins'],4*step)
                        self.assertEqual(reply['readers'],8*step)
                        self.assertEqual(reply['unobserved'],[])
                        self.assertTrue(all(n==step for n in reply['physical_reads'].values()))
                        self.assertEqual(reply['axis']['counts']['full_rows'],12*step)
                finally:
                    off=dict(stamp(),action='disable')
                    b.step('drained',off,name)
                    final=b.step('applied',off,name)
                self.assertEqual(final['operands'],initial['unmodified'])
                self.assertTrue(final['idle_audit'] and final['bytes_verified'])
                self.assertEqual(len(final['physical_recovery']),len(initial['undo']['before']))
            mode=s.RECIPES[name].mode
            check_group(mode,sites,prepared,written)
            if mode=='weight':
                self.assertIsNone(written[0]['written']['down_scale_sha256'])
            else:
                damaged=deepcopy(prepared)
                key=sites[1]['dispatch']['readers'][0]['down']+'.weight_scale_fp32'
                damaged[1]['undo']['before'][key]['sha256']='a'*64
                with self.assertRaisesRegex(ValueError,'QMM_SET_REPLICA'):
                    check_group(mode,sites,damaged)

    def test_ownership_drift(self):
        a=sim(0)
        target=a.inv.targets[s.PERSISTENT[0]]
        ctl=a.layers[0].mlp.experts.ascend_shared_experts
        ctl.moe_config.tp_group.ranks=[1,0]
        with self.assertRaisesRegex(ValueError,'SHARED_TP_GROUP'):
            a.inv.current(target.scope)
