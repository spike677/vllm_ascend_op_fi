"""CPU replay of installed four-member read bindings. No service or device."""
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_expert_slots as slots
from dcatpfi_tools import service_ep_scale as scale
from dcatpfi_tools.service_ep_gather_step import ColumnReaders
from dcatpfi_tools.service_ep_frames import RUNNER
from dcatpfi_tools.service_ep_temporary import StepPages
from fault_injection.b3.environment import fingerprint
# Keep the fixture patch on the same binding module after sys.modules rollback.
from fault_injection.b3 import service_expert_binding as binding
from fault_injection.b3.service_expert_domain import W4_CODE
from dcatpfi_tools.service_transition_evidence import Transition


class Replay:
    """A known all-gather column. Both source and idle owner execute the real hooks."""
    def __init__(self,reader,stack,*,early=False,detail=True):
        owner=reader.owner
        g=owner.identity['replica']
        self.engine=g['engine']
        self.hidden=2048
        self.source_len=1 if self.engine else 3
        self.ctx=NS(moe_comm_type=NS(name='ALLGATHER'),in_profile_run=False)
        self.ops=reader.inventory.ops
        self.calls=[]
        self.column=reader.column
        self.tp=slots.GroupCoordinator(owner.identity,'tp')
        if early:
            self.tp.all_gather=lambda x,dim=0:torch.cat((x,x),dim=dim)
        self.dp=self.column
        self.dp.gather=lambda x,dim=0:self.gathered
        self.dp.scatter=lambda x,dim=0:x[:3]*2
        self.tp.all_reduce=lambda x:x*2
        self.ctx.moe_comm_method=comm=reader.sites[0].comm
        self.dispatcher=d=comm.token_dispatcher
        d.token_dispatch=self.dispatch
        d.token_combine=self.combine
        comm.finalize=lambda hidden_states,reduce_results:self.dp.reduce_scatter(hidden_states)[:self.source_len]
        self.scores=torch.arange(3*256,dtype=torch.float32).reshape(3,256)
        idle=torch.zeros_like(self.scores)
        idle[0].fill_(float('nan'))
        self.gathered=torch.cat((self.scores,idle))
        self.local=idle[:1] if self.engine else self.scores
        self.layers=[]
        for site in reader.sites.values():
            layer=owner.runner.model.language_model.model.layers[site.layer]
            mlp=layer.mlp
            moe=mlp.experts
            self.layers.append(mlp)
            m=moe.routed_experts
            m.moe_config.tp_group=self.tp
            moe.moe_config=m.moe_config
            moe.gate=mlp.gate
            moe.is_internal_router=True
            moe._megamoe_shared_expert_fused=moe._shared_gate_add_enabled=False
            moe._should_reduce_routed_before_combine=lambda:early
            moe._fused_output_is_reduced=False
            if early:
                moe.ascend_shared_experts=NS(moe_config=moe.moe_config,weights_replicated=True,
                    parallel_mode=lambda:NS(name='SHARED_EXPERT_DATA_PARALLEL_ONLY'),
                    _finalize_local_dp_output=lambda part,meta:self.tp.all_gather(part,dim=0)[:meta[0]])
            moe.routed_scaling_factor=1
            moe.routed_output_transform=None
            moe._plain_tail_add=True
            moe._apply_router_linear=moe._compute_router_logits=self._apply_router_linear
            m.router._compute_routing=self.select
            moe._combine_shared_and_routed_output=lambda x,y:x+y
            moe._maybe_reduce_final_output=lambda x:x if early else self.tp.all_reduce(x)
            mlp.forward=partial(self.forward,moe)
        modules=slots.reader_modules(owner.identity,self.dp,self.tp)
        modules[scale.PREFIX+'moe_comm_method']=NS(_EXTRA_CTX=self.ctx)
        stack.enter_context(patch.dict(sys.modules,modules))
        stack.enter_context(patch.object(torch.ops,'_C_ascend',NS(**{scale.GMM_GATE:self.first})))
        setattr(self.ops,scale.GMM,self.second)
        self.ops.npu_moe_token_unpermute=self.merge
        # Workers replay serially. Publish the same counterpart frame that
        # would have preceded the score gather, using real page/ack checks.
        frames=[dict(runner=RUNNER,total=n,dummy=bool(i),profile=False,counts=[n],
                     requests=[fingerprint('placeholder' if i else 'request')],slots=[] if i else [0])
                for i,n in enumerate((3,1))]
        peer_frame=frames[1-self.engine]
        class Pages(StepPages):
            def __init__(pages,root,epoch,column,rank,*,capacity):
                root=Path(stack.enter_context(TemporaryDirectory()))
                super().__init__(root,epoch,column,rank,capacity=capacity)
                stack.callback(pages.close)
                pages.peer=StepPages(root,epoch,column,column[1-self.engine],capacity=capacity)
                stack.callback(pages.peer.close)

            def publish(pages,step,frame):
                super().publish(step,frame)
                pages.peer.publish(step,peer_frame)

            def consume(pages,step,local,extent):
                result=super().consume(step,local,extent)
                pages.peer.consume(step,peer_frame,extent)
                return result

        stack.enter_context(patch('dcatpfi_tools.service_ep_temporary.StepPages',Pages))
        stack.enter_context(patch.dict(os.environ,DCAT_EP_DETAIL='acceptance' if detail else ''))
        def schedule(frame,runner,capacity):
            assert runner is owner.runner and capacity==32
            n=self.source_len
            return frames[self.engine],(
                [None] if self.engine else [(fingerprint('request'),0,17+i) for i in range(n)])
        stack.enter_context(patch('dcatpfi_tools.service_ep_column_call.local_schedule',schedule))
        if not hasattr(scale,'ep_reader_stack'):
            # Frozen pre-capability wheels expected fixture source hashes.
            stack.enter_context(patch('fault_injection.b3.service_qsa_input._digest',return_value='fixture'))
            stack.enter_context(patch.dict(scale.MODULES,dict.fromkeys(scale.MODULES,'fixture')))
        stack.enter_context(patch.object(torch,'npu',NS(synchronize=lambda:None),create=True))

    def _apply_router_linear(self):
        return self.local

    def select(self,hidden,scores):
        order=[(i%4)*64+i//4 for i in range(8)]
        ids=torch.tensor([order[::-1],order,order]+[list(range(8))]*3,dtype=torch.int32)
        w=torch.full(ids.shape,1/8)
        w[3].fill_(float('nan'))
        return w,ids

    def dispatch(self,token_dispatch_input):
        pkt=token_dispatch_input
        ids=pkt.topk_ids
        local=pkt.routing.expert_map[ids.long()]>=0
        ordered=sorted(torch.where(local.flatten())[0].tolist(),key=lambda v:int(ids.flatten()[v]))
        inverse=torch.zeros(ids.numel(),dtype=torch.int32)
        for j,index in enumerate(ordered):
            inverse[index]=-j
        meta=NS(expanded_row_idx=inverse,topk_weights=pkt.topk_weights*local)
        return NS(group_list=torch.bincount((ids[local]%64).long(),minlength=64),group_list_type=1,
                  combine_metadata=meta,hidden_states=torch.ones((ids.numel(),self.hidden),dtype=torch.int8),
                  dynamic_scale=torch.ones(ids.numel()))

    def first(self,**kw):
        self.calls.append('W13')
        n=len(kw['x'])
        kw['x'].zero_()
        return torch.full((n,4),3,dtype=torch.int8),torch.ones(n)

    def second(self,**kw):
        self.calls.append('W2')
        return [torch.ones((len(kw['x'][0]),self.hidden),dtype=torch.bfloat16)]

    def merge(self,permuted_tokens,sorted_indices,probs):
        self.calls.append('merge')
        return torch.ones((len(probs),self.hidden),dtype=torch.bfloat16)

    def combine(self,hidden_states,combine_metadata):
        return self.ops.npu_moe_token_unpermute(permuted_tokens=hidden_states,
            sorted_indices=combine_metadata.expanded_row_idx.abs(),probs=combine_metadata.topk_weights.bfloat16())

    def forward(self,moe):
        m=moe.routed_experts
        gate=moe._apply_router_linear()
        padded=torch.nn.functional.pad(gate,(0,0,0,3-len(gate)))
        scores=self.dp.all_gather(padded)
        weights,ids=m.router._compute_routing(None,scores)
        pkt=NS(topk_ids=ids,topk_weights=weights,routing=NS(expert_map=m.ascend_expert_map,
               apply_router_weight_on_input=False,global_redundant_expert_num=0))
        d=self.dispatcher.token_dispatch(token_dispatch_input=pkt)
        y,z=getattr(torch.ops._C_ascend,scale.GMM_GATE)(group_list=d.group_list,group_list_type=1,
                x=d.hidden_states,x_scale=d.dynamic_scale,weight=[m.w13_weight],dequant_mode=0,
                weight_scale=[m.w13_weight_scale],weight_assist_matrix=[m.w13_scale_bias])
        output,=getattr(self.ops,scale.GMM)(group_list=d.group_list,group_list_type=1,x=[y],
                per_token_scale=[z],weight=[m.w2_weight],scale=[m.w2_weight_scale],bias=[m.w2_scale_bias],
                split_item=2,group_type=0,output_dtype=torch.bfloat16)
        v=self.dispatcher.token_combine(hidden_states=output,combine_metadata=d.combine_metadata)
        partial_result=m.comm.finalize(hidden_states=v,reduce_results=True)
        shared=torch.ones_like(partial_result)
        if moe._should_reduce_routed_before_combine():
            n=len(partial_result)
            shared=moe.ascend_shared_experts._finalize_local_dp_output(shared[:(n+1)//2],(n,n%2))
            partial_result=self.tp.all_reduce(partial_result)
        joined=moe._combine_shared_and_routed_output(shared,partial_result)
        return moe._maybe_reduce_final_output(joined)


class Columns(unittest.TestCase):
    def setUp(self):
        case=slots.ExpertScaleReview('test_ep4_gather_tensor_receipts')
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.column_env()
        self.assertIs(binding,sys.modules[binding.__name__])
        self.fixture=case.fixture

    def prepare(self,name,layers):
        group,owners,_=self.fixture(2,layers,name=name,sp=False,restart=True,columns=True)
        readers=[ColumnReaders(owner,sys.modules['torch_npu']) for owner in owners]
        with self.assertRaisesRegex(ValueError,'EP_COLUMN_SESSION'):
            readers[0].attach()
        ready=[owner.precommit() for owner in owners]
        applied=[owner.install(ready) for owner in owners]
        ctx=Transition(group.service,3,'tester',tuple(o.rank for o in owners),True,True,False,'disable')
        for reader in readers:
            reader.applied(applied)
        return group,readers,applied,ctx

    def test_attachment_and_complete_return(self):
        for name,early in ((None,False),(W4_CODE,False),(None,True),(W4_CODE,True)):
            group,readers,applied,ctx=self.prepare(name,[0,1])
            reports=[]
            stopped=[]
            for reader in readers:
                with ExitStack() as stack:
                    trial=Replay(reader,stack,early=early)
                    base=trial.tp.all_reduce
                    session=reader.attach()
                    with self.assertRaisesRegex(ValueError,'EP_COLUMN_SESSION'):
                        reader.attach()
                    self.assertEqual(sum(obj is trial.tp and k=='all_reduce'
                                         for obj,k,*_ in session.pins),1)
                    for step in (1,2):
                        for mlp in trial.layers:
                            result=mlp.forward()
                            self.assertIsNone(session.first_failure)
                            self.assertTrue(torch.all(result==(5 if early else 6)))
                    self.assertEqual(trial.calls,['W13','W2','merge']*4)
                    evidence=session.report()
                    self.assertEqual([(x['layer'],x['steps']) for x in evidence],[(0,2),(1,2)])
                    reports.append(evidence)
                    stopped.append(reader.stop(ctx,'off'))
                    self.assertIs(trial.tp.all_reduce,base)
                    self.assertFalse(session.pins)
            for layer in (0,1):
                for step in (1,2):
                    rows=[r[layer]['records'][step-1] for r in reports]
                    result=group.reconcile_gather_calls(applied,json.loads(json.dumps(rows)),
                                                        layer=layer,step=step)
                    self.assertEqual(result['business_pairs'],24)
                    self.assertTrue(result['tp_reduction_observed'] and result['dp_sum_words'])
                    self.assertFalse(result['final_contribution_proven'])
            reports=json.loads(json.dumps(reports,allow_nan=False))
            joined=group.reconcile_columns(applied,reports)
            self.assertTrue(all(('shared_rows_by_tp' in r)==early for r in joined['by_layer_step']))
            self.assertEqual((joined['tokens'],joined['layer_pairs'],joined['remote_to_idle']),(6,96,48))
            for role in ('w13','w2'):
                self.assertEqual(sum(joined['operand_pairs'][role].values()),96)
            self.assertFalse(joined['qualification_granted'] or joined['recovery_proven'])
            self.assertRaisesRegex(ValueError,'EP_COLUMN_MEMBERS',group.reconcile_columns,
                                   applied,reports[:-1])
            self.assertRaisesRegex(ValueError,'EP_COLUMN_REPORT',group.reconcile_columns,
                                   applied,reports[::-1])
            self.assertRaisesRegex(ValueError,'EP_COLUMN_MEMBERS',group.reconcile_columns,
                                   applied,[r[:-1] for r in reports])
            bad=json.loads(json.dumps(reports))
            bad[0][0]['decision']='0'*64
            self.assertRaisesRegex(ValueError,'EP_COLUMN_REPORT',group.reconcile_columns,applied,bad)
            bad=json.loads(json.dumps(reports))
            bad[0][1]['records'][0]['mlp']='0'*64
            self.assertRaisesRegex(ValueError,'EP_COLUMN_MLP_READER',group.reconcile_columns,applied,bad)
            bad=json.loads(json.dumps(reports))
            bad[0][1]['records'][0]['source'][0][2]+=1
            self.assertRaisesRegex(ValueError,'EP_COLUMN_SCHEDULE',group.reconcile_columns,applied,bad)
            pending=group.stopped(applied,stopped,ctx=ctx,operation='off')
            self.assertTrue(pending['stop_proven'] and pending['restart_required'])
            self.assertFalse(pending['traffic_released'] or pending['counts_as_online_clean'])

    def test_unsupported_route_cannot_be_counted(self):
        group,readers,applied,ctx=self.prepare(W4_CODE,[0])
        with ExitStack() as stack:
            reader=readers[0]
            trial=Replay(reader,stack)
            session=reader.attach()
            trial.ctx.moe_comm_type.name='MC2'
            trial.layers[0].forward()
            self.assertIn('EP_GATHER_BRANCH',session.first_failure)
            self.assertEqual(trial.calls,['W13','W2','merge'])
            with self.assertRaisesRegex(ValueError,'EP_LINK_INCOMPLETE'):
                session.report()
            with self.assertRaisesRegex(ValueError,'EP_COLUMN_UNRESOLVED'):
                reader.stop(ctx,'off')
            session.detach()

    def test_binding_drift_after_vote_holds_owner_before_hook_installation(self):
        group,readers,applied,ctx=self.prepare(None,[0])
        reader=readers[0]
        reader.owner.ballot='x'*64
        with self.assertRaisesRegex(ValueError,'EP_COLUMN_GENERATION'):
            reader.attach()
        self.assertIsNone(reader.session)
        self.assertEqual(reader.owner.phase,'uncertain')
        with self.assertRaisesRegex(ValueError,'EP_STOP_BUSY'):
            reader.stop(ctx,'off')

    def test_foreign_hook_invalidates_the_live_report(self):
        group,readers,applied,ctx=self.prepare(None,[0])
        with ExitStack() as stack:
            reader=readers[0]
            trial=Replay(reader,stack)
            session=reader.attach()
            trial.layers[0].forward()
            with patch.object(trial.tp,'all_reduce',lambda x:x):
                with self.assertRaisesRegex(ValueError,'EP_COLUMN_ROSTER'):
                    session.report()
            reader.stop(ctx,'off')

    def test_failed_binding_is_not_a_stop_or_permission_to_retry(self):
        group,readers,applied,ctx=self.prepare(W4_CODE,[0,1])
        with ExitStack() as stack:
            reader=readers[0]
            trial=Replay(reader,stack)
            peer=trial.tp.all_reduce
            peer._d032_v2=True
            untouched=trial.layers[0].forward
            with self.assertRaisesRegex(ValueError,'D032_BUSY'):
                reader.attach()
            self.assertIs(trial.tp.all_reduce,peer)
            self.assertIs(trial.layers[0].forward,untouched)
            self.assertFalse(reader.session.pins)
            self.assertEqual(reader.owner.phase,'uncertain')
            with self.assertRaisesRegex(ValueError,'EP_COLUMN_SESSION'):
                reader.attach()
            with self.assertRaisesRegex(ValueError,'EP_STOP_BUSY'):
                reader.stop(ctx,'off')

    def test_old_generation_cannot_remove_bindings(self):
        group,readers,applied,ctx=self.prepare(None,[0])
        old=Transition(group.service,2,'tester',ctx.ranks,True,True,False,'disable')
        with ExitStack() as stack:
            reader=readers[0]
            trial=Replay(reader,stack)
            session=reader.attach()
            before=trial.tp.all_reduce
            with self.assertRaisesRegex(ValueError,'EP_STOP_GENERATION'):
                reader.stop(old,'off')
            self.assertIs(trial.tp.all_reduce,before)
            self.assertTrue(session.pins)
            self.assertEqual(reader.owner.phase,'applied')
            reader.stop(ctx,'off')
            self.assertFalse(session.pins)
            self.assertEqual(reader.owner.phase,'restart_pending')
