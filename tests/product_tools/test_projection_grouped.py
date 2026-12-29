"""Contract tests for expert-local scale transfer. Never issues a device call."""
from types import SimpleNamespace
import unittest

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_projection import PROJECTIONS, transform_projection
from fault_injection.b3.service_projection_grouped import RoutedRows, ScaleRead


SPEC = PROJECTIONS['b3.row31.scale_transfer_corruption']


def fixture(*, local=False, empty=False, wrong=False):
    # Valid requests have one token each. Token 1 is padding. Physical
    # experts 0..2 are routed, expert 3 shared. Expert 0 processes row 2
    # before row 0. Neither source order nor filtering a prefix is correct.
    logical = torch.tensor([[0, 1], [2, 1], [2, 0]])
    physical = torch.tensor([[0, 1, 3], [2, 1, 3], [2, 0, 3]])
    expanded = torch.tensor([1, 3, 6, 4, 2, 7, -5, 0, 8])
    spans = [Span('a', 0, 1), Span('b', 2, 3)]
    counts = torch.tensor([2, 2, 2, 3])
    if local:
        counts = counts[1:3]
        expanded = torch.tensor([0, 1, 0, 2, 0, 0, 3, 0, 0])
    if empty:
        spans = [Span('a', 0, 1)]
        counts = counts[2:3]
        expanded = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 0])
    if wrong:
        expanded[0] = 3
    return RoutedRows.from_dispatch(logical, physical, expanded, counts, spans,
                                    experts=3, shared=1, local_start=2 if empty else int(local))


class Grouped(unittest.TestCase):
    def packet(self, role='w13', fused=False, local=False, empty=False, terminal=False):
        rows = fixture(local=local, empty=empty)
        w = torch.zeros((len(rows.counts), 8, 1), dtype=torch.int32)
        scale = torch.ones((len(w), 8), dtype=torch.int64)
        bias = torch.zeros((len(w), 8))
        if role == 'w2':
            scale = scale.unsqueeze(-2)
        obj = SimpleNamespace(**{role+'_weight':w, role+'_weight_scale':scale, role+'_scale_bias':bias})
        q = torch.arange(rows.total * 8, dtype=torch.int8).reshape(-1, 8)
        s = torch.arange(1., len(q) + 1)
        for j in range(rows.total):
            if j not in rows.indices:
                s[j] = float('nan')
        if role == 'w2':
            s = s[:, None]
        edge = ScaleRead(rows, SPEC, obj, role, (q, s), 3, terminal=terminal)
        data = dict(weight=[w], group_list_type=1, group_list=rows.counts)
        if fused:
            data.update(x=q, x_scale=s, weight_assist_matrix=[bias], weight_scale=[scale],
                        dequant_mode=0)
        else:
            data.update(x=[q], per_token_scale=[s], bias=[bias], group_type=0, split_item=2,
                        scale=[scale if role == 'w2' else scale.unsqueeze(-2)],
                        output_dtype=torch.bfloat16)
        return edge, data

    def test_reordered_and_masked(self):
        plan = fixture()
        self.assertEqual(plan.indices, (0,1,3,5))
        self.assertEqual(plan.owners, ((2,1,0),(0,0,0),(0,1,1),(2,0,2)))
        self.assertEqual(fixture(local=True).indices, (1,3))
        self.assertEqual(fixture(empty=True).indices, ())
        with self.assertRaisesRegex(ValueError, 'DISPATCH_ORDER'):
            fixture(wrong=True)

    def test_actual_arguments_and_original_storage(self):
        for role, fused in (('w13',True),('w13',False),('w2',False)):
            for kwargs in ({},dict(local=True),dict(empty=True)):
                edge, data = self.packet(role, fused, **kwargs)
                before = edge.s.view(torch.int32).clone()
                seen = []
                def consume(**kw):
                    seen.append(kw)
                    self.assertIs(kw['weight'][0],edge.weight)
                    self.assertIs(kw['x'] if fused else kw['x'][0],edge.q)
                    scales = kw['x_scale'] if fused else kw['per_token_scale'][0]
                    for j in range(len(scales)):
                        if j in edge.rows.indices:
                            self.assertEqual(scales[j].item(), (j + 1) / 256)
                        else:
                            self.assertEqual(scales[j].view(torch.int32).item(), before[j].item())
                    return 'read'
                value, receipt = edge.invoke(consume, (), data, fused=fused, current_stream=lambda:3)
                self.assertEqual(value, 'read')
                self.assertEqual(receipt['changed'], len(edge.rows.indices))
                self.assertTrue(edge.completed and torch.equal(edge.s.view(torch.int32),before))
                with self.assertRaisesRegex(ValueError, 'GROUP_CALL'):
                    edge.invoke(consume, (), data, fused=fused, current_stream=lambda:3)
                self.assertEqual(len(seen),1)

    def test_scale_transfer_shared_math(self):
        q = torch.ones((4, 8), dtype=torch.int8)
        s = torch.arange(1., 5)
        nq, ns, _ = transform_projection(q.float(), q, s, [Span('x',0,3)], SPEC)
        self.assertIs(nq,q)
        torch.testing.assert_close(ns, torch.tensor([1/256,2/256,3/256,4.]))

    def test_no_operator_on_unproven_binding(self):
        for target in ('x','per_token_scale','group_list','weight','scale','bias',
                       'group_list_type','counts','stream','nan','underflow'):
            edge, data = self.packet()
            if target == 'counts':
                data['group_list'][0] += 1
            elif target == 'group_list_type':
                data[target] = 0
            elif target == 'group_list':
                data[target] = data[target].clone()
            elif target in ('nan','underflow'):
                edge.s[0] = float('nan') if target == 'nan' else 1.e-45
            elif target != 'stream':
                data[target] = [data[target][0].clone()]
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, 'GROUP_'):
                edge.invoke(lambda **kw:self.fail('unexpected read'), (), data,
                            fused=False, current_stream=lambda:4 if target=='stream' else 3)

    def test_destructive_reader_keeps_original_codes(self):
        for problem in ('normal','output_alias','source','scale','stream'):
            with self.subTest(problem=problem):
                edge,data=self.packet(role='w2',terminal=True)
                snapshot=edge.q.clone()
                original=edge.s.clone()
                calls=[]
                def consume(**kw):
                    private=kw['x'][0]
                    self.assertNotEqual(private.data_ptr(),edge.q.data_ptr())
                    self.assertTrue(torch.equal(private,snapshot))
                    passed=kw['per_token_scale'][0]
                    expected=original.clone()
                    expected[list(edge.rows.indices)]/=256
                    self.assertTrue(torch.equal(passed.view(torch.int32),expected.view(torch.int32)))
                    calls.append(1)
                    private.fill_(11)
                    if problem=='source':
                        edge.q.fill_(12)
                    if problem=='scale':
                        passed.zero_()
                    return [private if problem=='output_alias' else private.float()]
                def run():
                    return edge.invoke(consume,(),data,fused=False,current_stream=lambda:
                                       4 if calls and problem=='stream' else 3)
                if problem=='normal':
                    _,proof=run()
                    self.assertEqual(proof['private_code_bytes'],snapshot.numel())
                    self.assertTrue(proof['private_code_changed'] and proof['source_intact'])
                    self.assertTrue(torch.equal(edge.q,snapshot))
                    self.assertTrue(torch.equal(edge.s.view(torch.int32),original.view(torch.int32)))
                else:
                    with self.assertRaisesRegex(ValueError,'GROUP_'):
                        run()
                    self.assertTrue(edge.unverified)
                self.assertEqual(calls,[1])
        with self.assertRaisesRegex(ValueError,'TERMINAL'):
            self.packet(terminal=True)

    def test_error_during_postcheck_cannot_report_safe(self):
        from unittest.mock import patch
        from fault_injection.b3.service_expert_reads import GroupedSession
        context='fault_injection.b3.service_projection_grouped'
        edge,data=self.packet()
        def op(**kw):
            return [edge.q.float()]
        def read(base,args,kw,fused,stream):
            with patch(context+'._same_words',side_effect=[True,RuntimeError('device read failed')]):
                edge.invoke(base,args,kw,fused=fused,current_stream=lambda:3)
        step=SimpleNamespace(phase='w2',reader=edge,read=read,spec=SPEC)
        session=SimpleNamespace(current=lambda:step,recovery_required=False)
        with self.assertRaisesRegex(RuntimeError,'device read failed'):
            GroupedSession.read(session,False,op,**data)
        self.assertTrue(session.recovery_required)
        self.assertTrue(edge.unverified and not edge.completed)

    def test_failed_read_and_drift(self):
        for issue in ('operator','codes','copied','scale'):
            edge, data = self.packet()
            def op(**kw):
                if issue == 'operator':
                    raise RuntimeError('test abort')
                if issue == 'codes':
                    kw['x'][0][0,0] += 1
                elif issue == 'copied':
                    kw['per_token_scale'][0][0] += 1
                else:
                    edge.s[0] += 1
            with self.assertRaisesRegex((RuntimeError,ValueError), 'GROUP_|test abort'):
                edge.invoke(op, (), data, fused=False, current_stream=lambda:3)
            self.assertTrue(edge.started and not edge.completed and edge.unverified)

class GroupOrder(unittest.TestCase):
    def call(self, fused):
        from fault_injection.b3.service_expert_reads import ExpertCall
        # Two requests, one padding row, and a nontrivial route permutation.
        obj=SimpleNamespace()
        for key,w,n in [('w13',8,16),('w2',8,8)]:
            setattr(obj,key+'_weight',torch.ones((3,w,n//8),dtype=torch.int32))
            s=torch.ones((3,n),dtype=torch.int64)
            setattr(obj,key+'_weight_scale',s if key=='w13' else s.unsqueeze(-2))
            setattr(obj,key+'_scale_bias',torch.ones((3,n)))
        ids=torch.tensor([[0,1],[2,1],[2,0]])
        route=SimpleNamespace(apply_router_weight_on_input=False,
                              global_redundant_expert_num=0,expert_map=None)
        x=SimpleNamespace(topk_ids=ids,hidden_states=torch.ones((3,8),dtype=torch.bfloat16),
                          topk_weights=torch.ones((3,2)),routing=route,layer=obj)
        site=SimpleNamespace(module=obj,scheme=object(),k=2,experts=3,hidden=8,local=8,fused=fused)
        spans=(Span('b',0,1),Span('a',2,3))
        live=ExpertCall(site,x,site.scheme,spans,SPEC,9)
        md=SimpleNamespace(expanded_row_idx=torch.tensor([1,3,4,2,5,0]),
                           topk_weights=x.topk_weights)
        mlp=SimpleNamespace(combine_metadata=md,layer=obj,group_list_type=1,
                            group_list=torch.tensor([2,2,2]),lora_context=None,
                            dynamic_scale=None,hidden_states=torch.ones((6,8),dtype=torch.bfloat16))
        packet=torch.zeros((6,8),dtype=torch.int8),torch.arange(1.,7)
        if fused:
            mlp.hidden_states,mlp.dynamic_scale=packet
        live.dispatched(x,mlp)
        live.compute(mlp,site.scheme)
        if not fused:
            live.quantized(mlp.hidden_states,packet)
        return live,mlp,packet

    def test_dispatch_to_first_real_reader(self):
        for fused in (False,True):
            live,mlp,packet=self.call(fused)
            obj=mlp.layer
            seen=[]
            hidden=torch.ones((6,8),dtype=torch.int8)
            scales=torch.arange(11.,17)
            def read(**kwargs):
                measure=kwargs['x_scale'] if 'x_scale' in kwargs else kwargs['per_token_scale'][0]
                expected=torch.arange(1.,7) if not seen else torch.arange(11.,17)
                expected[[0,1,3,5]]/=256
                self.assertTrue(torch.equal(measure,expected))
                seen.append('x_scale' in kwargs)
                if seen==[True]:
                    return hidden,scales
                return [torch.ones((6,16 if len(seen)==1 else 8),dtype=torch.bfloat16)]
            for role,pair in [('w13',packet),('w2',(hidden,scales))]:
                m=role=='w13' and fused
                kw=dict(group_list=mlp.group_list,group_list_type=1,weight=[getattr(obj,role+'_weight')])
                s=getattr(obj,role+'_weight_scale')
                bias=[getattr(obj,role+'_scale_bias')]
                if m:
                    kw.update(x=pair[0],weight_scale=[s],x_scale=pair[1],dequant_mode=0,
                              weight_assist_matrix=bias)
                else:
                    kw.update(x=[pair[0]],scale=[s.unsqueeze(-2) if role=='w13' else s],
                              bias=bias,per_token_scale=[pair[1]],split_item=2,group_type=0,
                              output_dtype=torch.bfloat16)
                result=live.read(read,(),kw,m,lambda:9)
                if role=='w13' and not m:
                    activation=lambda a,x,m:x[:,:8]
                    with self.assertRaisesRegex(ValueError,'GROUP_GATE_CONSUMER'):
                        live.activate(activation,mlp,result[0].clone(),live.site.scheme)
                    active=live.activate(activation,mlp,result[0],live.site.scheme)
                    with self.assertRaisesRegex(ValueError,'GROUP_ACTIVATION'):
                        live.activation(mlp,active.clone(),(hidden,scales))
                    live.activation(mlp,active,(hidden,scales))
            down=result[0]
            with self.assertRaisesRegex(ValueError,'MLP_RETURN'):
                live.finish_mlp(down.clone())
            live.finish_mlp(down)
            with self.assertRaisesRegex(ValueError,'COMBINE'):
                live.combine(down,SimpleNamespace(**vars(mlp.combine_metadata)))
            live.combine(down,mlp.combine_metadata)
            out=down[:3]
            live.combined(out)
            proof=live.finish(SimpleNamespace(routed_out=out))
            self.assertEqual([r['changed']for r in proof],[4,4])
            self.assertEqual(seen,[fused,False])

    def test_owner_ticket_and_two_shards(self):
        from fault_injection.b3.service_expert_binding import verify_group,prepared_shards,FILTER,METHOD
        from copy import deepcopy
        from fault_injection.b3.service_reader_bindings import grouped_readers
        dispatch=dict(filter=FILTER,partial_scope=True,required='AllGather/count',
                      adapter='w4a8_grouped.4',readers=grouped_readers([False,True]),
                      protected_offsets=['w13_weight_offset','w2_weight_offset'],
                      paths=['e1','e2'],experts=3,intermediate=32,fused=[False,True])
        rows=[dict(site='test',method=METHOD,dispatch=deepcopy(dispatch),tp=[0,1],rank=i,
                   ownership=dict(layout='intermediate_shard',first=16*i,stop=16*(i+1),experts=[0,3]),
                   ticket=str(i),witness='w'+str(i)) for i in range(2)]
        verify_group(rows,[0,1])
        for change in ('name','version'):
            broken=deepcopy(rows)
            for b in broken:
                if change=='name':
                    b['dispatch']['readers']['w13'][1]='npu_quant_matmul'
                else:
                    b['dispatch']['adapter']='w4a8_grouped.2'
                    del b['dispatch']['readers']
            with self.assertRaisesRegex(ValueError,'GROUP_READER_'):
                verify_group(broken,[0,1])
        prepared=[dict(unmodified=dict(count=16,rank=i,ticket=str(i),sha256=str(i)*64,bytes=1024,
                  quant_sha256='a'*64,offsets={p+'.'+k:'b'*64 for p in dispatch['paths']
                                              for k in dispatch['protected_offsets']}))
                  for i in (0,1)]
        discovery={str(i):row for i,row in enumerate(rows)}
        self.assertTrue(prepared_shards(prepared,discovery,[0,1]))
        for broken in (prepared[:1],prepared[::-1],[prepared[0],prepared[0]]):
            self.assertFalse(prepared_shards(broken,discovery,[0,1]))
        for broken in (rows[:1],rows[::-1],[rows[1],rows[1]]):
            with self.assertRaises(ValueError):
                verify_group(broken,[0,1])
        rows[1]['ownership']['first']=0
        with self.assertRaisesRegex(ValueError,'OWNERSHIP'):
            verify_group(rows,[0,1])

    def test_switch_explicit_role_only(self):
        from unittest.mock import patch
        import os
        from dcatpfi_tools import service_dedicated_worker as d
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-grouped-scale',
                        DCAT_DEDICATED_DP='isolated-q4-1x2'):
            self.assertEqual(d.scope(),('b3.row31.scale_transfer_corruption',))
            self.assertEqual(d.projection_adapter().FILTER,dict(module_glob='*.mlp.experts.routed_experts'))
            os.environ['DCAT_DEDICATED_DP']='isolated-v41-1x2'
            with self.assertRaises((ValueError,RuntimeError)):
                d.scope()

class InstalledGroup(unittest.TestCase):
    def test_scope_reentry_rollback_and_audited_execution(self):
        from contextlib import ExitStack
        from unittest.mock import patch
        import sys
        from fault_injection.b3 import service_expert_binding as b
        from fault_injection.b3.service_projection_binding import BoundInventory
        from test_projection_producer_session import Fixture
        from test_projection_manifest import release
        ns=SimpleNamespace
        fixture=Fixture(False)
        runner=fixture.runner
        runner.batch_sharder=None
        config=runner.vllm_config.model_config.hf_text_config
        config.moe_intermediate_size=16
        config.hidden_size=8
        config.num_experts=3
        config.num_experts_per_tok=2
        h,doc=release()
        plan=doc['models']['q4']
        plan['geometry']={k:getattr(config,k)for k in plan['geometry']}
        runtime={'runner':'v2'}
        identity=dict(boot='job',hardware='cpu',software={'sha256':'abc'},runtime=runtime,
                      versions={},rank=0,tp=[0,1],ep=None,measure=False,plugin=False,profile='q4-tp2')
        ops=fixture.ops
        ops.get_npu_format=lambda w:29 if w.dtype==torch.int32 else 2
        seen=[]
        def gmm(**kw):
            # The two scheduled sequences own rows zero and one. The
            # third is padding whose two expert slots must read 1.0.
            seen.append(kw['per_token_scale'][0].clone())
            return [torch.ones((6,kw['weight'][0].shape[2]*8),dtype=torch.bfloat16)]
        ops.npu_grouped_matmul=gmm

        class AscendW4A8DynamicFusedMoEMethod:
            use_expert_weight_list=False
            is_per_channel_weight=True
            def supports_fused_activation(self,act):
                return False
            def apply(self):
                raise AssertionError
            def apply_gmm1(self):pass
            def apply_gmm2(self):pass
            def apply_act_quant(self,mlp,src):
                return torch.zeros_like(src,dtype=torch.int8),torch.ones(len(src))

        def dispatch(token_dispatch_input):
            return ns(hidden_states=torch.zeros((6,8),dtype=torch.int8),
                      dynamic_scale=torch.ones(6),group_list=torch.tensor([2,2,2]),group_list_type=1,
                      combine_metadata=ns(topk_weights=token_dispatch_input.topk_weights,
                                           expanded_row_idx=torch.tensor([1,3,4,2,5,0])))
        def combine(hidden_states,combine_metadata):
            return hidden_states[:3]
        def compute(mlp,scheme):
            layer=mlp.layer
            def op(slot,q,s):
                return ops.npu_grouped_matmul(x=[q],weight=[getattr(layer,slot+'_weight')],
                    scale=[getattr(layer,slot+'_weight_scale').reshape(3,1,-1)],
                    bias=[getattr(layer,slot+'_scale_bias')],per_token_scale=[s],
                    group_list=mlp.group_list,group_list_type=1,split_item=2,
                    group_type=0,output_dtype=torch.bfloat16)[0]
            gate=op('w13',mlp.hidden_states,mlp.dynamic_scale)
            active=mlp_mod._unified_apply_activation(mlp,gate,scheme)
            down=op('w2',*scheme.apply_act_quant(mlp,active))
            return down,None
        mlp_mod=ns(_unified_apply_activation=lambda a,x,m:x[:,:8])
        comm_mod=ns(apply_moe_mlp=compute)
        dispatcher=ns(token_dispatch=dispatch,token_combine=combine,top_k=2,num_experts_local=3)
        def call(fused_experts_input,quant_method):
            obj=dispatcher.token_dispatch(token_dispatch_input=fused_experts_input)
            obj.lora_context=None
            obj.layer=fused_experts_input.layer
            result,_=comm_mod.apply_moe_mlp(obj,quant_method)
            return ns(routed_out=dispatcher.token_combine(hidden_states=result,combine_metadata=obj.combine_metadata))
        comm=ns(fused_experts=call,token_dispatcher=dispatcher)
        comm_mod._EXTRA_CTX=ns(moe_comm_method=comm,in_profile_run=False)
        layers=runner.model.language_model.model.layers
        for i,decoder in enumerate(layers):
            decoder.layer_idx=i
            decoder.use_sequence_parallel=decoder.use_hc_sequence_parallel=decoder.mlp.is_sequence_parallel=False
            decoder.mlp.gate=ns(weight=torch.ones((3,8)))
            layer=decoder.mlp.experts.routed_experts
            layer.moe_config=ns(tp_size=2,tp_rank=0,dp_size=1,ep_size=1,is_sequence_parallel=False)
            layer.router=ns()
            layer.quant_method.quant_method=AscendW4A8DynamicFusedMoEMethod()
            layer.activation='silu'
            layer.mix_placement=False
            layer.ascend_expert_map=None
            layer.apply_router_weight_on_input=layer.global_redundant_expert_num=False
            for role,width in [('w13',16),('w2',8)]:
                setattr(layer,role+'_weight',torch.ones((3,8,width//8),dtype=torch.int32))
                scale=torch.ones((3,width),dtype=torch.int64)
                setattr(layer,role+'_weight_scale',scale if role=='w13' else scale.unsqueeze(-2))
                setattr(layer,role+'_scale_bias',torch.ones((3,width)))
                setattr(layer,role+'_weight_offset',torch.zeros(3,width,1))
        def execute(batch):
            runner.prepare_inputs(batch)
            for layer in layers:
                module=layer.mlp.experts.routed_experts
                inputs=ns(layer=module,hidden_states=torch.ones((3,8)),topk_ids=torch.tensor([[0,1],[2,1],[2,0]]),
                          topk_weights=torch.ones((3,2)),
                          routing=ns(apply_router_weight_on_input=False,global_redundant_expert_num=0,expert_map=None))
                comm.fused_experts(fused_experts_input=inputs,quant_method=module.quant_method.quant_method)
        runner.execute_model=execute
        cache=BoundInventory(runner,identity,'job',h,plan)
        name,=b.NAMES
        with ExitStack() as stack:
            for attr,value in [('sources',{}),('inspect_path',comm),('deployment',runtime),('gather_for',comm)]:
                stack.enter_context(patch.object(b,attr,return_value=value))
            stack.enter_context(patch.object(b,'SOURCES',{}))
            stack.enter_context(patch('fault_injection.b3.service_expert_reads._stream',return_value=1))
            stack.enter_context(patch.dict(sys.modules,{b.PREFIX+'moe_comm_method':comm_mod,b.PREFIX+'moe_mlp':mlp_mod}))
            inv=b.Inventory(runner,identity,cache,ops,names=b.NAMES)
            obj=b.GroupedBinding(runner,inv.targets[name],ops)
            stack.enter_context(patch.object(cache,'view',side_effect=AssertionError('reselection')))
            for i in (1,2):
                stamp=dict(service='q',action='enable',owner='x',generation=i)
                before=obj.step('drained',stamp,name)['unmodified']
                obj.step('applied',stamp,name)
                self.assertTrue(obj.matches())
                if i==1:
                    after=obj.step('rolled_back',stamp,name)
                else:
                    for _ in range(2):
                        fixture.run(2)
                    proof=obj.snapshot()
                    self.assertFalse(proof['idle'])
                    self.assertEqual(proof['readers'],4*len(layers))
                    self.assertTrue(all(x.tolist()==[1,1/256,1/256,1/256,1/256,1] for x in seen))
                    self.assertEqual(len(seen),proof['readers'])
                    with self.assertRaisesRegex(ValueError,'WRONG_BINDING'):
                        obj.step('drained',dict(stamp,action='disable',owner='y'),name)
                    stamp['action']='disable'
                    obj.step('drained',stamp,name)
                    after=obj.step('applied',stamp,name)
                self.assertEqual(after['operands'],before)
                self.assertTrue(after['idle_audit'] and obj.snapshot()['idle'])
                self.assertIs(ops.npu_grouped_matmul,gmm)
                self.assertIs(dispatcher.token_dispatch,dispatch)
                self.assertIs(comm_mod.apply_moe_mlp,compute)
            layers[-1].mlp.experts.routed_experts.w2_weight=torch.zeros((3,8,1),dtype=torch.int32)
            with self.assertRaisesRegex(ValueError,'STORAGE_CHANGED'):
                obj.audit()

class ProjectionReaderBindings(unittest.TestCase):
    def test_shared_semantics_and_model_resolution(self):
        from dataclasses import fields
        from fault_injection.b3.service_catalogue import CONTRACTS, Role, ALIAS, PROJECTION
        self.assertEqual([f.name for f in fields(Role)],['key','version','timing','restore','consumer'])
        self.assertEqual(PROJECTION.consumer,'quantized_product')
        for c in CONTRACTS.values():
            for model in ('q4','v41'):
                self.assertTrue(c.role.reader(model))
        self.assertNotEqual(ALIAS.reader('q4'),ALIAS.reader('v41'))
        for model in (None,'other'):
            with self.assertRaisesRegex(ValueError,'SERVICE_MODEL'):
                ALIAS.reader(model)

    def test_recipe_in_discovery_and_active_status(self):
        from dcatpfi_tools.service_control import site_recipe
        from fault_injection.b3.service_expert_binding import NAMES
        from fault_injection.b3.service_reader_bindings import grouped_readers
        ident={'runtime':{'model_role':'qkv'}}
        name,=NAMES
        group=grouped_readers([False,True])
        selected=dict(site='test',readers=group)
        ctrl=SimpleNamespace(grouped=True,pinned=selected,current=dict(site='test'))
        a=site_recipe(ctrl,name,ident,selected)
        self.assertEqual(a,site_recipe(ctrl,name,ident,ctrl.current))
        self.assertEqual(a['consumer_role'],'quantized_product')
        self.assertEqual(a['reader_bindings']['w13'],['npu_grouped_matmul','grouped_matmul_swiglu_quant_v2'])
        self.assertNotIn('npu_quant_matmul',a['consumer'])
        with self.assertRaisesRegex(RuntimeError,'SERVICE_READER_SCOPE'):
            site_recipe(ctrl,name,ident,dict(site='test'))
        ctrl.grouped=False
        self.assertEqual(site_recipe(ctrl,name,ident,dict(site='test'))['consumer'],'npu_quant_matmul')
        for bad in ([],[0,1],[True,None]):
            with self.assertRaises(ValueError):
                grouped_readers(bad)
