"""CPU AllGather fixture for scheduled selector -> combine -> finalize, including undo."""
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch

from fault_injection.b3.service_catalogue import (CONTRACTS, ROUTING_NAME, OVERFLOW_NAME,
                                                   SERVICE_ONLY, describe)
from fault_injection.b3.service_moe import Q4MoE, V41MoE, PREFIX, BASE, MODEL, AMD, UPSTREAM
from fault_injection.b3.service_worker import Binding
from dcatpfi_tools.b3_public_names import PUBLIC, service_public_names


class Router:
    eplb_state=None

    def _compute_routing(self,x,scores,indices_type,input_ids=None):
        values,ids=torch.topk(scores,2,dim=1)
        return torch.softmax(values,dim=1),ids

    def _select_experts(self,x,scores):
        return self._compute_routing(x,scores,None,input_ids=None)


class Ops:
    def npu_moe_token_unpermute(self,*,permuted_tokens,sorted_indices,probs):
        self.calls+=1
        self.probs=probs
        unsorted=permuted_tokens[sorted_indices].reshape(len(probs),2,-1)
        return (unsorted*probs.unsqueeze(-1)).sum(1)


class Dispatcher:
    num_experts_local=4
    top_k=2
    def token_dispatch(self,*,token_dispatch_input):
        p=token_dispatch_input
        experts=p.topk_ids.flatten()
        order=torch.argsort(experts,stable=True)
        slots=torch.argsort(order)
        if self.bad:
            slots[0]=slots[1]
        md=NS(expanded_row_idx=slots,topk_weights=p.topk_weights,restore_shape=p.hidden_states.shape)
        return NS(group_list_type=1,group_list=torch.bincount(experts,minlength=4),combine_metadata=md,
                  hidden_states=p.hidden_states[order//2])

    def token_combine(self,*,hidden_states,combine_metadata):
        md=combine_metadata
        return self.ops.npu_moe_token_unpermute(permuted_tokens=hidden_states,
                    sorted_indices=md.expanded_row_idx.abs(),probs=md.topk_weights.to(hidden_states.dtype))


class Comm:
    def finalize(self,*,hidden_states):
        return hidden_states


class Quant:
    def apply(self,x,w,ids,comm):
        d=comm.token_dispatcher
        original=w.clone()
        p=NS(topk_weights=w,topk_ids=ids,hidden_states=x,
             routing=NS(expert_map=None,apply_router_weight_on_input=False,global_redundant_expert_num=0))
        r=d.token_dispatch(token_dispatch_input=p)
        computed=r.hidden_states*(1+ids.flatten().sort().values.unsqueeze(1))
        merged=d.token_combine(hidden_states=computed,combine_metadata=r.combine_metadata)
        if not torch.equal(original,w):
            raise RuntimeError('consumer overwrote selection')
        return comm.finalize(hidden_states=merged)


class Expert:
    ascend_expert_map=None
    moe_config=None
    def __init__(self):
        self.quant_method=Quant()
        self.router=Router()

    def _select_experts(self,x,scores):
        return self.router._select_experts(x,scores)

    def forward_impl(self,x,scores,comm):
        w,ids=self._select_experts(x,scores)
        return self.quant_method.apply(x,w,ids,comm)


class Engine:
    def _apply_router_linear(self,x):
        return torch.nn.functional.linear(x,self.gate.weight)

    def _compute_router_logits(self,x):
        return torch.nn.functional.linear(x,self.gate.weight)


class Mlp:
    is_sequence_parallel=hash=False
    def __init__(self,internal,branch):
        # A 4-way gate with the same two routed experts for all three valid tokens.
        self.gate=NS(weight=torch.tensor([[3.,0.],[1.35,0.],[0.,0.],[.1,0.]]),tid2eid=None)
        self.experts=Engine()
        self.experts.routed_experts=Expert()
        self.experts.gate=self.gate
        self.experts.is_internal_router=internal
        self.branch=branch

    def forward(self,x):
        scores=(getattr(self.experts,self.branch)(x) if self.experts.is_internal_router
                else torch.nn.functional.linear(x,self.gate.weight))
        return getattr(self,'actual',self.experts).routed_experts.forward_impl(x,scores,self.comm)+1


class Runner:
    def __init__(self,layer):
        self.layer=layer
        self.backbone=NS(decoder_replay_start=1,decoder_replay_layers=None,end_layer=1,start_layer=0)
        self.model=NS(get_submodule=lambda p:self.backbone if p=='language_model.model' else
                      layer.mlp if p.endswith('.mlp') else layer)
        self.vllm_config=NS(model_config=NS(hf_text_config=NS(num_hidden_layers=1)))

    def prepare_inputs(self):
        pass
    _prepare_inputs=prepare_inputs

    def execute_model(self,live):
        if live:
            live.steps+=1
            live.frame=(dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['a','b'],
                        token_row_ranges=dict(a=[0,2],b=[2,3])),dict(a=2,b=1))
        return self.layer.mlp.forward(torch.ones((3,2)))

class Invocation(unittest.TestCase):
    def exercise(self,name,adapter,branch,*,drift=None,rollback=False):
        m=Mlp(branch is not None,branch)
        d=Dispatcher()
        d.ops=Ops()
        d.bad=False
        d.ops.calls=0
        m.comm=comm=Comm()
        comm.token_dispatcher=d
        layer=NS(layer_idx=0,use_sequence_parallel=False,use_hc_sequence_parallel=False,mlp=m)
        runner=Runner(layer)
        ctx=NS(moe_comm_method=comm,in_profile_run=False)
        modules={PREFIX+'moe_comm_method':NS(MoECommType=NS(ALLGATHER=0),
                  AllGatherCommImpl=Comm,get_moe_comm_method=lambda *a:comm,_EXTRA_CTX=ctx),
                 PREFIX+'fused_moe':NS(AscendMoERunner=Engine),
                 PREFIX+'routed_experts':NS(AscendRoutedExperts=Expert),
                 PREFIX+'token_dispatcher':NS(TokenDispatcherWithAllGather=Dispatcher),
                 BASE:NS(BaseRouter=Router),AMD:NS(Qwen4ExpSparseMoeBlock=Mlp),
                 UPSTREAM:NS(Qwen3NextSparseMoeBlock=Mlp),MODEL:NS(DeepseekV41MoE=Mlp)}
        baseline=runner.execute_model(None)
        binding=Binding(runner,m,adapter,d.ops,measure=True,role=CONTRACTS[name].role)
        stamp=dict(service='cpu',owner='a',generation=2,action='enable')
        with patch.dict(sys.modules,modules):
            binding.step('drained',stamp,name)
            binding.step('applied',stamp,name)
            if drift=='replay':
                runner.backbone.decoder_replay_start=0
            if drift=='foreign':
                # Simulate a nested context resolving this MLP to a different
                # runner. Both use the same dispatcher, not the same selector.
                m.actual=Mlp(False,None).experts
            if drift=='dispatch':
                ctx.moe_comm_method=object()
            if drift=='map':
                m.experts.routed_experts.router._use_gating_top_k_with_map=True
            if drift=='pool':
                m.experts.routed_experts.router._expert_pool_binding=NS(dspark_expert_pool=NS(active=True))
            if drift=='order':
                d.bad=True
            live=binding.live
            for _ in range(2):
                y=runner.execute_model(live)
            report=binding.snapshot()
            if rollback:
                binding.step('rolled_back',stamp,name)
            else:
                stamp['action']='disable'
                binding.step('drained',stamp,name)
                binding.step('applied',stamp,name)
        self.assertTrue(binding.audit()['idle_audit'])
        self.assertFalse(live.pins)
        for obj,attr in [(m,'forward'),(d,'token_dispatch'),(d,'token_combine'),
                         (d.ops,'npu_moe_token_unpermute'),(comm,'finalize')]:
            self.assertNotIn(attr,vars(obj))
        d.bad=False
        self.assertTrue(torch.equal(runner.execute_model(None),baseline))
        self.assertEqual(d.ops.calls,4)
        self.assertEqual(report['attempts']['attempts'],2)
        if drift:
            self.assertEqual(report['attempts']['failed'],2,report)
            self.assertEqual(report['attempts']['hits'],0)
            self.assertEqual(report['routing']['calls'],0)
            if drift=='foreign':
                self.assertEqual(report['first_failure'],'MOE_FOREIGN_EXPERT')
            if drift in ('dispatch','pool','map','replay','foreign'):
                self.assertTrue(torch.equal(y,baseline))
        else:
            self.assertEqual(report['attempts']['hits'],2,report)
            self.assertFalse(torch.equal(y,baseline))
            proof=report['routing']
            self.assertEqual((proof['calls'],proof['changed']),(2,2))
            self.assertEqual(proof['first']['2-multi']['step'],1)
            self.assertEqual(proof['eligible'],{'0':2} if name==OVERFLOW_NAME else {})
            self.assertEqual(proof['owned'],2 if name==OVERFLOW_NAME else 0)
            evidence=report['examples']['2-multi']['detail']['metrics']
            if name==OVERFLOW_NAME:
                self.assertEqual(evidence['physical'],0)
                self.assertEqual(len(evidence['physical_sha256']),64)
                self.assertEqual((evidence['assigned'],evidence['changed'],evidence['capacity']),(3,1,2))
                self.assertTrue(torch.equal(y[:2],baseline[:2]))
                self.assertEqual(evidence['before_scores'],evidence['selector_input'])
            else:
                self.assertNotEqual(evidence['before_scores'],evidence['selector_input'])
            self.assertEqual(evidence['first_ids'],[0,1])
            self.assertEqual(evidence['first_physical'],[0,1])
            self.assertEqual(evidence['combined'],evidence['finalized'])

    def test_original_operators_and_cleanup(self):
        for name in (ROUTING_NAME,OVERFLOW_NAME):
            for cls,branch in [(Q4MoE,'_apply_router_linear'),(Q4MoE,'_compute_router_logits'),(V41MoE,None)]:
                with self.subTest(cls=cls,name=name,branch=branch):
                    self.exercise(name,cls,branch)

    def test_changed_dispatch_and_invalid_permutation(self):
        for reason in ('dispatch','order','map','pool'):
            self.exercise(OVERFLOW_NAME,Q4MoE,'_apply_router_linear',drift=reason,rollback=True)

    def test_replay_drift_fails_closed(self):
        for mode in ('replay','foreign'):
            for name in (ROUTING_NAME,OVERFLOW_NAME):
                self.exercise(name,V41MoE,None,drift=mode,rollback=True)

    def test_extra_names_are_service_only(self):
        current=service_public_names()
        self.assertEqual(len(PUBLIC),65)
        for name,record in SERVICE_ONLY.items():
            self.assertNotIn(record['public'],PUBLIC)
            self.assertEqual(current[record['public']]['internal_name'],name)
            self.assertEqual(describe(name)['row'],record['row'])

class PublicCommands(unittest.TestCase):
    def test_scoped_cli_and_registry(self):
        from contextlib import redirect_stdout
        import configparser
        import io
        import os
        from tempfile import TemporaryDirectory
        from dcatpfi_tools import b3_cli,b3_registry
        from dcatpfi_tools.records import section
        names={v['public'] for v in SERVICE_ONLY.values()}
        cfg=configparser.ConfigParser(interpolation=None)
        cfg.read_string(b3_registry.cfe_text(names))
        self.assertEqual(len(cfg.sections()),len(names))
        with TemporaryDirectory() as tmp, patch.dict(os.environ,{'DCAT_B3_OPERATIONS':tmp}), redirect_stdout(io.StringIO()):
            os.environ.pop('DCAT_CAPABILITY_DEPLOYMENT',None)
            for internal,entry in SERVICE_ONLY.items():
                name=entry['public']
                seen=[]
                def request(verb,body):
                    seen.append((verb,body))
                    if verb=='status' and len(seen) in (2,4):
                        return dict(exit_code=0,active_key=dict(generation=1,name=internal),ranks=[
                            dict(rank=i,value=dict(owner='cpu',recipe=dict(name=internal))) for i in (0,1)])
                    return dict(exit_code=4,code='TEST_ONLY',state_unchanged=True)
                for letter,verb in [('+','enable'),('?','status'),('-','disable')]:
                    argv=cfg[section(name)][letter].replace('#mechanism#',name).split()
                    self.assertEqual(argv,['dcatpfi-registry',verb,name])
                    self.assertEqual(b3_registry.main(argv[1:],names=names,transport=request),4)
                self.assertEqual([s[0] for s in seen],['enable','status','status','status','clean'])
                self.assertEqual(seen[-1][1]['expected'],dict(generation=1,name=internal))
                self.assertEqual(seen[0][1]['name'],internal)
                seen.clear()
                self.assertEqual(b3_cli.main(['inject '+name],names=names,transport=request),4)
                self.assertEqual(seen[0][1]['name'],internal)
                seen.clear()
                self.assertEqual(b3_cli.main(['inject '+name],transport=request),4)
                self.assertEqual(b3_registry.main(['enable',name],transport=request),4)
                self.assertEqual(b3_cli.main(['inject weight.requant_bias'],names=names,transport=request),4)
                self.assertFalse(seen)

class LayerDomains(unittest.TestCase):
    class Body:
        start_layer=0
        def __init__(self,n,start):
            self.end_layer=n
            self.decoder_replay_start=start
            self.decoder_replay_layers=NS(run_layers=self._run_replay_layers) if start<n else None
        def _run_replay_layers(self):
            raise AssertionError('discovery may not execute a layer')

    def instance(self,n,start):
        body=self.Body(n,start)
        layers=[NS(layer_idx=i,use_sequence_parallel=False,mlp=Mlp(False,None)) for i in range(n)]
        cfg=NS(num_hidden_layers=n)
        def find(path):
            if path=='language_model.model':
                return body
            return layers[int(path.split('.')[-1])]
        return NS(model=NS(get_submodule=find),vllm_config=NS(model_config=NS(hf_text_config=cfg)),
                  decoder_replay=body.decoder_replay_layers),body,layers

    def test_last_real_uncompressed_non_hash(self):
        from fault_injection.b3.service_moe import target_layer
        for n,stop in ((4,3),(40,21),(4,4),(9,7)):
            run,body,layers=self.instance(n,stop)
            self.assertIs(target_layer(run,False)[1],layers[stop-1].mlp)
            layers[stop-1].mlp.hash=True
            self.assertIs(target_layer(run,False)[1],layers[stop-2].mlp)
            for item in layers[:stop]:
                item.mlp.gate.tid2eid=object()
            with self.assertRaisesRegex(ValueError,'MOE_NO_ROUTED_LAYER'):
                target_layer(run,False)

    def test_refuse_missing_boundary_and_foreign_replay(self):
        from fault_injection.b3.service_moe import target_layer
        for mut in ('owner','invalid','missing','wrong_context','inactive'):
            run,body,layers=self.instance(4,3)
            if mut=='owner':
                run.decoder_replay.run_layers=self.Body(4,3)._run_replay_layers
            elif mut=='invalid':
                body.decoder_replay_start=5
            elif mut=='missing':
                del body.decoder_replay_start
            elif mut=='wrong_context':
                run.decoder_replay=None
            elif mut=='inactive':
                body.decoder_replay_layers=None
            with self.assertRaisesRegex(ValueError,'MOE_REPLAY'):
                target_layer(run,False)
