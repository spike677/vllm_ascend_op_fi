"""Qwen4 paired binding. Use the real selectors and adapters with CPU operator substitutes."""
from copy import deepcopy
import inspect
import os
import sys
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
import numpy as np

from fault_injection.b3 import service_local_roles as roles
from test_service_replicas import group
import test_text_replica as text

g,m,a=roles.gate,roles.mlp,roles.sampler
API='vllm.v1.worker.gpu.sample.sampler'


class Linear(nn.Module):
    def __init__(self,up):
        super().__init__()
        self.output_partition_sizes=[4,4]
        self.input_size_per_partition=4
        self.weight=torch.ones((8 if up else 4,4),dtype=torch.bfloat16)

    def forward(self,x):
        return x,None


class Act(nn.Module):
    def forward_oot(self,x):
        return sys.modules['torch_npu'].npu_swiglu(x)


class Shared:
    situ_activation=None

    def parallel_mode(self):
        return NS(name=self.mode)

    def _select_mlp_path(self):
        return NS(name=g.LINEAR)

    def enqueue_gate_up_after_router(self):
        raise AssertionError

    def _prepare_local_dp_input(self,x):
        p=self.moe_config.tp_group
        pad=(-len(x))%p.world_size
        z=torch.nn.functional.pad(x,(0,0,0,pad))
        return z.chunk(p.world_size)[p.rank_in_group],(len(x),pad)

    def _prepare_linear_input_for_overlap(self,layer,x):
        return x.clone() if getattr(self,'copy',False) else x

    def part2(self,x):
        return self.layer.down_proj(x)[0]

    def _finish_linear_wrapped_mlp(self,s):
        act=self.layer.act_fn.forward_oot(s.gate_up)
        return self.part2(self._prepare_linear_input_for_overlap(self.layer.down_proj,act))

    def _finish_shared_mlp(self,s,events):
        return self._finish_linear_wrapped_mlp(s)

    def _finalize_local_dp_output(self,x,meta):
        return self.moe_config.tp_group.all_gather(x,dim=0)[:meta[0]]

    def forward(self,x):
        meta=None
        if self.mode==g.LAYOUTS[1]:
            x,meta=self._prepare_local_dp_input(x)
        s=NS(gate_up=torch.cat((x,2*x),dim=1),hidden_states=x,
             path=self._select_mlp_path(),local_dp_metadata=meta)
        y=self._finish_shared_mlp(s,None)
        return y if meta is None else self._finalize_local_dp_output(y,meta)


class Experts:
    pass


class Expert(nn.Module):
    is_sequence_parallel=False

    def __init__(self,p):
        super().__init__()
        self.gate=Linear(True)
        shared=self.shared_expert=nn.Module()
        shared.act_fn=Act()
        shared.gate_up_proj=Linear(True)
        shared.down_proj=Linear(False)
        self.experts=Experts()
        c=self.experts.ascend_shared_experts=Shared()
        c.layer=shared
        c.mode=g.LAYOUTS[int(p.world_size>1)]
        c.moe_config=self.experts.moe_config=NS(tp_group=p,is_sequence_parallel=False)

    def forward(self,x):
        # A nonzero replicated routed contribution alongside the split shared branch.
        return self.experts.ascend_shared_experts.forward(x)+x


class Residual(nn.Module):
    hc_count=2
    hyper_hidden_size=8

    def combine(self,x,y):
        return x+y.repeat(1,2)

    def combine_and_mix(self,x,y):
        return self.combine(x,y)


class Decoder(nn.Module):
    layer_idx=3
    use_sequence_parallel=use_hc_sequence_parallel=False

    def forward(self,x,positions):
        return self.mlp(x)


class Kernel:
    def __init__(self,fn):
        self._impl=fn

    def __call__(self,*args,**kw):
        return self._impl(*args,**kw)


class Sampler:
    use_flashinfer=use_xpu_sampler=False
    trace_replay_state=None

    def __init__(self):
        self.sampling_states=NS(temperature=NS(gpu=torch.ones(32)),seeds=NS(gpu=torch.arange(32)+4))

    def _sample_random(self):
        pass

    def sample(self,b):
        state=self.sampling_states
        values=sys.modules[API].gumbel_sample(torch.ones(b.num_reqs,16),b.expanded_idx_mapping,
                     state.temperature.gpu,state.seeds.gpu,b.positions[b.logits_indices],
                     is_drafting=False,apply_temperature=False)
        return NS(sampled_token_ids=values[:,None]),torch.tensor([int(not b.discard)]*b.num_reqs)


class Runner(text.Runner):
    __module__='vllm_ascend.worker.v2.model_runner'

    def __init__(self,p,engine):
        super().__init__(p.world_size,engine)
        self.vllm_config.model_config.hf_text_config.hidden_size=4
        self.sampler=Sampler()
        self.third=third=Decoder()
        self.fourth=fourth=nn.Module()
        fourth.layer_idx=4
        fourth.use_hc_sequence_parallel=False
        fourth.attn_hyper_connection=Residual()
        third.mlp=Expert(p)
        self.model.language_model.model.layers.add_module('3',third)
        self.model.language_model.model.layers.add_module('4',fourth)
        self.c=third.mlp.experts.ascend_shared_experts
        self.loaded=modules(p)

    def sample(self,hidden_states,input_batch):
        return self.sampler.sample(input_batch)

    def execute_model(self,s,dummy_run=False,is_profile=False):
        b=self.prepare_inputs(s)
        if not s.total_num_scheduled_tokens:
            return
        p=torch.tensor(s.positions)
        x=torch.full((len(p),4),1.875,dtype=torch.bfloat16)
        y=self.third(x,positions=p)
        z=self.fourth.attn_hyper_connection.combine_and_mix(x.repeat(1,2),y)
        b.discard=getattr(s,'discard',False)
        b.positions=p
        b.logits_indices=torch.tensor(b.query_start_loc_np[1:])-1
        b.num_computed_prefill_tokens_np=np.zeros(b.num_reqs)
        b.prefill_len_np=b.num_scheduled_tokens+int(b.discard)
        b.expanded_idx_mapping=torch.tensor(b.idx_mapping_np)
        self.sampler.sampling_states.temperature.gpu.fill_(float(not getattr(s,'greedy',False)))
        return self.sample(z,b)


def modules(p):
    sources={**a.SOURCES['q4'],**m.Q4_SOURCES,g.SHARED:g.SHARED_HASH['q4'],
             g.MOE:g.SOURCES['q4'][g.MOE],g.ACTIVATION:g.ACTIVATION_HASH}
    data={k:NS(sha=v) for k,v in sources.items()}
    data['torch_npu']=NS(npu_swiglu=lambda x:x[:,:4]*x[:,4:])
    data[g.ACTIVATION].AscendSiluAndMul=Act
    data[g.MOE].AscendMoERunner=Experts
    data[g.SHARED].AscendSharedExperts=Shared
    data[m.AMD].Qwen4ExpDecoderLayer=Decoder
    data[m.AMD].Qwen4ExpSparseMoeBlock=Expert
    data[m.HC].AscendTextGatedResidual=Residual
    data[m.UPSTREAM].Qwen3NextSparseMoeBlock=Expert
    data[API].Sampler=Sampler
    fn=lambda logits,mapping,t,seeds,pos,**kw:pos%16
    data[API].gumbel_sample=Kernel(fn)
    path='vllm.v1.worker.gpu.sample.gumbel.gumbel_sample'
    data[Runner.__module__]=NS(NPUModelRunner=Runner)
    cat=data['vllm_ascend.ops.triton.sample.categorical_sample']
    cat._categorical_sample_main=cat.categorical_sample=fn
    data['vllm.triton_utils.dispatcher'].KernelOverride=Kernel
    data['vllm.triton_utils.dispatcher']._registry={path:(None,fn)}
    data['vllm_ascend.triton_kernel_overrides'].TRITON_KERNEL_OVERRIDES={path:fn}
    data['vllm.distributed.parallel_state']=NS(get_tp_group=lambda:p)
    return data


def install(test,c):
    test.enterContext(patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-dp-roles'))
    test.enterContext(patch.object(roles,'runner_signature',lambda r,**kw:inspect.signature(r.execute_model)))
    for mod in (m,g,a):
        test.enterContext(patch.object(mod,'_digest',lambda module:module.sha))
    c.runners=[]
    c.inv=[]
    for x in c.ids:
        p=group(x['tp'],x['rank'])
        def gather(x,dim,p=p):
            shards=[torch.zeros_like(x) for _ in p.ranks]
            shards[p.rank_in_group]=x
            return torch.cat(shards,dim)
        p.all_gather=gather
        r=Runner(p,x['replica']['engine'])
        x["runtime"]=roles.deployment(r)
        c.runners.append(r)
        with patch.dict(sys.modules,r.loaded):
            c.inv.append(roles.Inventory(r,x))
        test.assertFalse(c.inv[-1].errors)

class Roles(TestCase):
    def setup_group(self,width=2):
        c=self.c=text.Replica()
        self.addCleanup(c.doCleanups)
        c.setUp()
        if width!=2:
            c.group(width)
        install(self,c)
        return c

    def rows(self,name):
        c=self.c
        records=[]
        for i,r in zip(c.inv,c.runners):
            with patch.dict(sys.modules,r.loaded):
                records.append(i.discovery([name])[name])
                self.assertTrue(records[-1]['candidate_only'],records[-1])
        roles.verify_sites(records,c.owners,c.ids,name)
        return records

    def live(self,name,k=0):
        c=self.c
        r=c.runners[k]
        self.enterContext(patch.dict(sys.modules,r.loaded))
        _,target,cls=c.inv[k].target(name)
        obj=cls(r,target,c.inv[k],roles.CONTRACTS[name])
        obj.attach()
        self.addCleanup(obj.detach)
        return r,obj

    def test_actual_group(self):
        c=self.setup_group()
        for name in roles.NAMES:
            good=self.rows(name)
            for rows in (good[::-1],good[:-1],good[:-1]+[good[0]]):
                with self.assertRaises(ValueError):
                    roles.verify_sites(rows,c.owners,c.ids,name)
        tampered=deepcopy(self.rows(roles.GATE_NAME))
        tampered[-1]['ownership']['member']=0
        tampered[-1]['witness']=roles._proof(c.ids[-1],tampered[-1])
        with self.assertRaisesRegex(ValueError,'LOCAL_GATE_MEMBER'):
            roles.verify_sites(tampered,c.owners,c.ids,roles.GATE_NAME)

    def test_sampling_requires_the_real_sample_arguments(self):
        c=self.setup_group()
        runner=c.runners[0]
        with patch.dict(sys.modules,runner.loaded), \
                patch.object(Runner,'sample',lambda self,input_batch,hidden_states:None), \
                self.assertRaisesRegex(ValueError,'SAMPLER_CALL'):
            a.inspect_reader(runner,'q4')

    def test_scheduler(self):
        self.setup_group()
        r,obj=self.live(roles.GATE_NAME,3)
        for count in (1,3,7,8,33):
            r.execute_model(text.batch(positions=range(count)))
            step=obj.report()['replica_axis']['steps'][-1]['receipt']
            self.assertTrue(step['down'] and step['returned'])
            self.assertEqual((step['valid'],step['changed']),(count//2,count//2))
        r.execute_model(text.batch(positions=[]),dummy_run=True)
        self.assertIsNone(obj.first_failure)
        self.assertEqual(obj.dummy,1)

    def test_tp1_and_changed_down(self):
        self.setup_group(1)
        self.rows(roles.GATE_NAME)
        r,obj=self.live(roles.GATE_NAME,1)
        r.execute_model(text.batch())
        self.assertEqual(obj.coverage['changed'],3)
        r.c.copy=True
        r.execute_model(text.batch())
        self.assertEqual(obj.first_failure,'GATE_DOWN_OPERAND')

    def test_mlp(self):
        self.setup_group()
        r,obj=self.live(roles.MLP_NAME)
        r.execute_model(text.batch(positions=(11,12,13)))
        event,=obj.entries
        self.assertEqual(event['receipt'],dict(selected=1,changed=1,physical=3,valid=3,first=[11],reader='combine_and_mix'))

    def test_cdf(self):
        self.setup_group()
        r,obj=self.live(roles.SAMPLING_NAME)
        for pos in (0,1,2,3,4):
            s=text.batch(key='req' if pos<4 else 'other',positions=[pos])
            s.greedy=pos==3
            s.discard=pos==2
            r.execute_model(s)
        self.assertEqual([z['used'][0] for z in obj.entries],[0,0,2,3,0])
        self.assertEqual(obj.entries[2]['tokens'],[None])
        self.assertEqual(obj.entries[3]['selected'],[])
        self.assertEqual(obj.report()['sampling']['changed'],2)
        self.assertNotEqual(obj.entries[0]['requests'],obj.entries[4]['requests'])

    def check_group(self,name):
        from tools.service_validation import paired_roles as pr
        c=self.setup_group()
        records=self.rows(name)
        sites={str(s['rank']):s for s in records}
        reports={}
        for k,row in enumerate(records):
            r,live=self.live(name,k)
            for pos in [[0,1,2],[3],[4],[5]]:
                r.execute_model(text.batch(key='seq'+str(k//2),positions=pos))
            reports[row['rank']]=deepcopy(live.report())
        def validate(batch):
            return pr.summarize(c.owners,c.ids,name,batch,None,sites)
        self.assertTrue(all(z['changed_and_read'] for z in validate(reports)))
        with self.assertRaisesRegex(ValueError,'LOCAL_WORKERS'):
            validate(dict(list(reports.items())[:-1]))
        duplicate=deepcopy(reports)
        for member in c.owners.tp[1]:
            for s in duplicate[member]['replica_axis']['steps']:
                s['requests']=reports[c.owners.tp[0][0]]['replica_axis']['steps'][0]['requests']
        with self.assertRaisesRegex(ValueError,'LOCAL_DP_OWNERS'):
            validate(duplicate)
        return validate,reports,c.owners.tp[0][1]

    def test_gate_proof(self):
        validate,reports,k=self.check_group(roles.GATE_NAME)
        reports[k]['replica_axis']['steps'][-1]['receipt']['changed']=1
        with self.assertRaisesRegex(ValueError,'LOCAL_GATE_SLICE'):
            validate(reports)

    def test_mlp_proof(self):
        validate,reports,k=self.check_group(roles.MLP_NAME)
        reports[k]['replica_axis']['steps'][-1]['receipt']['first'][0]+=1
        with self.assertRaisesRegex(ValueError,'LOCAL_MLP_POSITION'):
            validate(reports)

    def test_cdf_proof(self):
        validate,reports,k=self.check_group(roles.SAMPLING_NAME)
        self.assertTrue(all(g['repeated_sequences']==1 for g in validate(reports)))
        reports[k]['replica_axis']['steps'][-1]['seeds']=['1'*64]
        with self.assertRaisesRegex(ValueError,'CDF_SEED'):
            validate(reports)

    def test_no_cross_request_collision(self):
        from tools.service_validation.paired_roles import _counter
        from collections import Counter
        states={}
        repeated=set()
        for req,pos in [('request1',3),('request2',4)]:
            item=dict(requests=[req],counts=[1],slots=[31],valid=[0],selected=[0],random=[True],
                      seeds=['1'*64],positions=[pos],used=[0],tokens=[17])
            _counter(item,1,states,repeated,Counter())
        self.assertFalse(repeated)
