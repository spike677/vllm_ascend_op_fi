"""Cross-DP routing tests use local TP shards. No native collective is replaced in production."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import hashlib
import sys
import threading
import unittest
import torch

from fault_injection.b3.bindings import combine, declarations, gathered
from fault_injection.b3 import service_catalogue as cat, service_moe as moe
from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
from fault_injection.b3.service_moe_call import Forward
from fault_injection.b3.service_composite import BranchSpec, CompositePlan


class FusedMC2CommImpl:
    def prepare(self,hidden_states,router_logits,replace_allreduce=False):
        p=self.prepare_finalize
        return NS(router_logits=router_logits.chunk(p.tp_size)[p.tp_rank],
                  hidden_states=hidden_states.chunk(p.tp_size)[p.tp_rank],
                  padded_hidden_states_shape=hidden_states.shape,
                  mc2_mask=torch.ones(3,dtype=torch.bool))

    def finalize(self,hidden_states,reduce_results,padded_hidden_states_shape):
        return self.prepare_finalize.finalize(hidden_states,reduce_results,padded_hidden_states_shape)

    def fused_experts(self,fused_experts_input,quant_method=None):
        if quant_method is not None:
            torch.ops._C_ascend.dispatch_ffn_combine(
                expert_idx=fused_experts_input.topk_ids,probs=fused_experts_input.topk_weights.to(torch.float32))
        out,_=self._apply_cann_mega_moe(fused_experts_input,None,is_decode_only_node=False)
        return NS(routed_out=out)

    def _apply_cann_mega_moe(self,fused_experts_input,weights,is_decode_only_node=False):
        return self.mega_moe(fused_experts_input.hidden_states,
                             fused_experts_input.topk_ids.to(torch.int32),
                             fused_experts_input.topk_weights.to(torch.float32))


def route_cycle(rank, capacity=False, *, communication=None, width=4, dp=2, drift=False, log2phy=None, periodic=None, mapped=False, mapper=None):
    """Can also run with the installed Ascend class and a CPU mock at the kernel boundary."""
    tp=rank%width
    score=(torch.arange(3*width*8).reshape(-1,8).float()%13-5.2)/13+rank//width
    original=score.clone()
    hidden=torch.arange(3*width*16,dtype=torch.bfloat16).view(-1,16)
    kernel=[]
    def consume(data,ids,weights,*args,**kw):
        kernel.append((ids.clone(),weights.clone()))
        return data.clone(),torch.ones(8,dtype=torch.int32)
    comm=communication or FusedMC2CommImpl()
    if not communication:
        comm.prepare_finalize=NS(tp_size=width,tp_rank=tp)
        comm.token_dispatcher=NS()
    comm.prepare_finalize.finalize=lambda y,*a,**kw:y.repeat(width,1)
    comm.mega_moe=consume
    combine.fused_interface(comm)
    ctx=NS(moe_comm_method=comm,in_profile_run=False,use_mega_moe=True)
    selected=[]
    def select(data,logits,*a,**kw):
        weights,ids=torch.topk(logits.float().softmax(-1),2)
        selected.append((logits.clone(),ids.clone(),weights.clone()))
        return weights,physical(ids) if mapped else ids
    def physical(ids):
        if periodic is not None:
            if mapper is not None:
                return mapper(ids, periodic)
            return periodic[(torch.arange(len(ids)) % len(periodic))[:,None], ids.long()]
        return ids if log2phy is None else log2phy[ids.long()]
    state = None if periodic is None else NS(expert_replica_routing_table=periodic)
    router=NS(_compute_routing=select,eplb_state=state,_use_gating_top_k_with_map=mapped)
    spec=cat.CONTRACTS[cat.OVERFLOW_NAME if capacity else cat.ROUTING_NAME]
    run=NS(is_internal_router=True,_compute_router_logits=lambda x:score,_apply_router_linear=lambda x:x)
    def route(x):
        prepared=comm.prepare(hidden_states=x,router_logits=run._compute_router_logits(x))
        w,k=router._compute_routing(prepared.hidden_states,prepared.router_logits,None)
        raw=NS(hidden_states=prepared.hidden_states,topk_ids=k if mapped else physical(k),
               topk_weights=w+1 if drift else w,routing=NS(mc2_mask=prepared.mc2_mask),layer=expert,
               quant=NS(quant_type=getattr(comm,'test_quant_type','W4A8_DYNAMIC')),weights=NS(w1=[],w2=[],w1_scale=[],w2_scale=[],
               w1_scale_bias=None,w2_scale_bias=None,shared_w1=None))
        result=comm.fused_experts(fused_experts_input=raw)
        return comm.finalize(hidden_states=result.routed_out,reduce_results=True,
                             padded_hidden_states_shape=prepared.padded_hidden_states_shape)
    expert=NS(forward_impl=route,moe_config=NS(num_experts=8))
    module=NS(member=rank,forward=lambda x:expert.forward_impl(x))
    x=object.__new__(SqueezeV2)
    x._init_schedule(NS(),module,NS(npu_moe_token_unpermute=lambda:None),spec,True)
    x.router,x.run,x.expert,x.paths=router,run,expert,{}
    x.width,x.shared,x.experts,x.log2phy=16,0,8,log2phy
    x.model,x.bound,x.dispatcher='v41',lambda:True,comm.token_dispatcher
    x.branches={} if capacity else {'fused_mc2':(comm,comm.token_dispatcher)}
    # A capacity binding can coexist with a comm planner offering both choices.
    if capacity:
        x.branches={'all_to_all_v':(NS(prepare=lambda:None,finalize=lambda:None),
                                     NS(token_dispatch=lambda:None,token_combine=lambda:None))}
    x.steps=1
    reader=(gathered.GatheredForward if dp>1 else Forward)(x)
    x.frame=(dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['req'],
                  token_row_ranges={'req':[0,len(hidden)]}),{'req':len(hidden)})
    with patch.dict(sys.modules,{moe.PREFIX+'moe_comm_method':NS(_EXTRA_CTX=ctx)}):
        reader.install()
        x.thread=threading.get_ident()
        try:
            assert module.forward(hidden).shape==hidden.shape
            report=x.report()
        finally:
            x.thread=x.frame=None
            x.detach()
    assert x.report()['idle'] and torch.equal(score,original) and len(kernel)==len(selected)==1
    received,ids,w=selected[0]
    native=original.chunk(width)[tp]
    if capacity or drift:
        assert report['attempts']['failed']==1 and not report['attempts']['hits']
        code=report['first_failure']
        assert (code['code'] if type(code) is dict else code)==(
            'FUSED_SOURCE_UNEXPOSED' if capacity else 'MOE_FUSED_SELECTION'),code
        if capacity:
            assert torch.equal(received,native)
    else:
        assert report['attempts']['hits']==1 and not report['attempts']['failed'],report
        step=native.abs().amax(1,keepdim=True)/spec.gain
        assert torch.equal(received,(native/step).round()*step) and not torch.equal(native,received)
        assert torch.equal(physical(ids),kernel[0][0]) and torch.equal(w,kernel[0][1])
        assert reader.consumed['fused_mc2'].calls==1
        assert reader.consumed['fused_mc2'].snapshot()['fused_readers']=={'cann_mega_moe':1}
    return dict(rank=rank,query=report,clean=x.report()['idle'],pins=len(x.pins))


class Acceptance(unittest.TestCase):
    def test_cann_moe_routes_and_hidden_capacity(self):
        for count in (1,2):
            for rank in range(count*4):
                route_cycle(rank,dp=count)
                route_cycle(rank,True,dp=count)
        route_cycle(1,drift=True)

    def test_permuted_experts_and_periodic_eplb(self):
        ids = torch.arange(8, dtype=torch.int32).roll(3)
        for rank in range(8):
            route_cycle(rank, log2phy=ids)
            for mapped in (True, False):
                route_cycle(rank, periodic=ids.repeat(2,1), mapped=mapped)

    def test_fused_mapping_and_replica_drift(self):
        from fault_injection.b3.quant_squeeze import Span
        logical = torch.tensor([[0,1],[0,1],[1,0]], dtype=torch.int32)
        weight = torch.ones_like(logical, dtype=torch.float32)
        request = NS(topk_ids=torch.tensor([[2,0],[1,0],[0,2]]), topk_weights=weight, routing=NS())
        args = (logical, weight, request, [Span('r',0,3)], 2)
        table = torch.tensor([[2,0],[1,0]])
        proof = combine.fused_plan(*args, table, physical_count=3)
        self.assertEqual(proof.logical, ((0,1),(0,1),(1,0)))
        for bad in (torch.tensor([0,0]), torch.tensor([2,1]), torch.ones(2),
                    torch.tensor([1]), torch.tensor([[0,1],[1,0]])):
            with self.assertRaisesRegex(ValueError, 'MOE_'):
                combine.fused_plan(*args, bad)
        request.topk_ids[0,0] = 1
        with self.assertRaisesRegex(ValueError, 'MOE_PHYSICAL_IDS'):
            combine.fused_plan(*args, table, physical_count=3)

    def test_selector_weights_check_only_scheduled_rows(self):
        w=torch.tensor([[.7,.3],[float('nan'),float('nan')],[.8,.2]],dtype=torch.bfloat16)
        expected=w.clone()
        valid=(0,2)
        self.assertTrue(combine.match_weights(w,expected,valid))
        self.assertFalse(combine.match_weights(w,expected,(0,1,2)))
        expected[2,1]=.4
        self.assertFalse(combine.match_weights(w,expected,valid))
        self.assertFalse(combine.match_weights(w,expected[:2],valid))

    def test_unquantized_qsa_and_expert_chain(self):
        from fault_injection.b3.service_model_manifest import Selection
        from fault_injection.b3.bindings import adapters,topology
        raw=(Path(__file__).resolve().parents[2]/'models/q4_bf16.model.json').read_bytes()
        doc=Selection('q4_bf16','external',hashlib.sha256(raw).hexdigest(),raw).native_document
        rows=declarations.catalogue(doc)
        skipped=[r for r in rows.values() if r['status']!='candidate']
        self.assertEqual(len(rows)-len(skipped),31)
        self.assertEqual(len(skipped),13)
        self.assertEqual(sum(r['reason']=='INTEGER_PROJECTION_REQUIRED' for r in skipped),10)
        self.assertTrue(all(rows[n]['status']=='not_applicable' for n in cat.TILING_NAMES))
        cls=type('AscendUnquantizedFusedMoEMethod',(),{})
        for rank in range(4):
            topology.geometry(doc['projection'],2,4)
            runner=NS(model=NS(),sampler=object())
            for role in cat.ROLES:
                for path in adapters.points(doc,role):
                    owner=runner if doc['layer_roles']['roles'][role.key]['scope']=='runner' else runner.model
                    for key in path.split('.'):
                        if not hasattr(owner,key):
                            setattr(owner,key,NS())
                        owner=getattr(owner,key)
            self.assertEqual(len(adapters.inventory(doc,runner)),18)
            group = [2*(rank//2),2*(rank//2)+1]
            identity=dict(boot='bf16',rank=rank,tp=group,ep=list(range(4)),
                          replica=dict(run='test',world=list(range(4)),engine=rank//2))
            plans={}
            for name,row in rows.items():
                if row['status']!='candidate':
                    continue
                role=cat.CONTRACTS[name].role
                rule=doc['layer_roles']['roles'][role.key]
                writers=tuple((p,role.key) for p in adapters.points(doc,role))
                edge=BranchSpec(role.key,rule,writers,(rule['reader'],))
                plan=CompositePlan.resolve(name,identity,(edge,edge),
                                           NS(method='describe',roles=(role.key,)))
                self.assertEqual(len(plan.branches),1)
                plans[name]=role.key
            self.assertEqual(len(plans),31)
            self.assertEqual(set(plans.values()),{role.key for role in cat.ROLES})
            obj=NS(quant_method=cls())
            with patch.dict(sys.modules,{moe.PREFIX+'routed_experts':NS(AscendUnquantizedFusedMoEMethod=cls)}):
                self.assertEqual(moe.expert_methods(obj),(obj.quant_method,))
                with self.assertRaisesRegex(ValueError,'MOE_METHOD_UNSUPPORTED'):
                    moe.expert_methods(NS(quant_method=NS()))

    def test_qsa_private_input_on_each_bf16_shard(self):
        from fault_injection.b3.bindings.execution import LinearBinding
        from fault_injection.b3.bindings.linear import Target,pointers
        from fault_injection.b3.service_admission import ownership
        from fault_injection.b3.service_profiles import Q4

        class AscendUnquantizedLinearMethod:
            def apply(self,layer,x,bias=None):
                self.last=x
                return torch.nn.functional.linear(x,layer.weight,bias)

        name,=[k for k,c in cat.CONTRACTS.items() if c.role is cat.PROJECTION and c.mode=='previous']
        spec=cat.CONTRACTS[name]
        g=NS(num_attention_heads=16,num_key_value_heads=2,head_dim=256)
        for rank in range(4):
            model=torch.nn.Module()
            mod=model.qkv_proj=torch.nn.Linear(8,16,bias=False,dtype=torch.bfloat16)
            mod.quant_method=scheme=AscendUnquantizedLinearMethod()
            mod.total_num_heads,mod.total_num_kv_heads,mod.head_size=32,2,256
            runner=NS(model=model,vllm_config=NS(model_config=NS(hf_text_config=g)))
            group=(rank//2*2,rank//2*2+1)
            part=ownership(runner,mod,Q4,rank,group)
            self.assertEqual(part['kv'],[rank%2,rank%2+1])
            self.assertEqual(part['columns'],[4096,256,256])
            items=(('qkv_proj',mod),)
            t=Target(items,name,group,rank%2,vars(g),False,pointers(items),'qsa_bf16')
            from fault_injection.b3 import service_worker as worker
            rules={cat.PROJECTION.key:dict(scope='projection',paths=['qkv_proj'],adapters=['qsa_bf16'])}
            facts=dict(site='qkv_proj',branch='qsa_bf16')
            with patch.object(worker,'_candidate',return_value=(facts,t,LinearBinding)):
                self.assertIs(worker.candidate(runner,dict(roles=rules))[1],t)
                model.qkv_proj=torch.nn.Linear(8,16,bias=False,dtype=torch.bfloat16)
                with self.assertRaisesRegex(ValueError,'DECLARED_ROLE_TARGET'):
                    worker.candidate(runner,dict(roles=rules))
                model.qkv_proj=mod
            live=LinearBinding(runner,t,NS(),spec,measure=True)
            live.projection_hooks()
            src=torch.arange(40,dtype=torch.bfloat16).reshape(5,8)
            original=src.clone()
            live.thread=threading.get_ident()
            live.frame=(dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['q'],
                         token_row_ranges={'q':[0,4]}),{'q':4})
            try:
                scheme.apply(mod,src)
                self.assertNotEqual(scheme.last.data_ptr(),src.data_ptr())
                self.assertTrue(torch.equal(scheme.last[3],original[2]))
                self.assertTrue(torch.equal(scheme.last[4],original[4]))
                self.assertTrue(torch.equal(src,original))
                self.assertEqual(live.report()['attempts']['hits'],1)
            finally:
                live.frame=live.thread=None
                live.detach()
            self.assertTrue(live.report()['idle'])
            scheme.apply(mod,src)
            self.assertIs(scheme.last,src)


class NativeRoleSelection(unittest.TestCase):
    def test_native_tp_sum_keeps_live_adapter_with_replica_identity(self):
        from fault_injection.b3 import service_tp_site as site
        for model in ('q4','v41'):
            identity=dict(replica={'tp':[0,1]},profile=model,roles={'tp_local_quant_sum':{}})
            trigger=object()
            with patch.object(site,'_point',return_value=({'site':'projection'},trigger,object)) as point:
                facts,owner,adapter=site.candidate(None,identity,cat.CONTRACTS[cat.TP_NAME])
            self.assertIs(owner,trigger)
            self.assertIs(adapter,object)
            self.assertEqual(facts['site'],'projection')
            self.assertIsNone(point.call_args.args[3])

    def test_q4_mlp_default_selects_real_next_reader(self):
        from fault_injection.b3 import service_mlp as mlp
        for count,point in ((4,2),(5,3),(40,3)):
            layers=[NS(layer_idx=i,use_hc_sequence_parallel=False,attn_hyper_connection=object())
                    for i in range(count)]
            runner=NS(model=NS(get_submodule=lambda path:layers))
            name,layer,reader=mlp.owners(runner,'q4')
            self.assertEqual(name,'language_model.model.layers.%d.mlp'%point)
            self.assertIs(layer,layers[point])
            self.assertIs(reader,layers[point+1].attn_hyper_connection)
            layers[point+1].use_hc_sequence_parallel=True
            with self.assertRaisesRegex(ValueError,'MLP_Q4_FOLLOWING'):
                mlp.owners(runner,'q4')
        runner=NS(model=NS(get_submodule=lambda path:[NS()]))
        with self.assertRaisesRegex(ValueError,'MLP_Q4_FOLLOWING'):
            mlp.owners(runner,'q4')
