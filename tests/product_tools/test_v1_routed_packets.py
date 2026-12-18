"""EP keeps the full allocation, but the destination prefix belongs to this rank."""
import unittest
from dataclasses import dataclass
from types import SimpleNamespace as Box

from dcatpfi_tools.service_ep_inputs import NAMES, ADAPTER, METHOD, FILTER, contract, verify_group, prepared_shards
from fault_injection.b3.service_routed_inputs import RoutedInput, storage

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_expert_packets import RoutedBatch
from fault_injection.b3.service_projection_grouped import RoutedRows
from fault_injection.b3.service_worker import RECIPES


def spec(mode):
    s, = (s for s in RECIPES.values() if getattr(s, 'mode', None) == mode)
    return s


def fixture(allocation=6, order=None):
    # Local experts 2 and 3 own (token, k) = (2,1),(1,0) | (0,1).
    # The other entries of expanded are non-local, even if in range.
    ids = torch.tensor([[1,3],[2,0],[1,2]])
    spans = (Span('a',0,1), Span('b',1,3))
    order = torch.tensor([0,2,-1,1,0,0] if order is None else order)
    return RoutedRows.from_dispatch(ids,ids,order,torch.tensor([2,1]),spans,
        experts=4,local_start=2,allocation=allocation), spans


class RoutedPackets(unittest.TestCase):
    def test_expert_ownership_not_total_storage(self):
        rows, spans = fixture()
        b = RoutedBatch.from_rows(rows,spans,3)
        self.assertEqual(b.total,6)
        self.assertEqual(b.origins,(0,1,2))
        self.assertEqual(b.slots,(2,1,0))
        self.assertEqual(b.previous,((0,1),))
        self.assertEqual(rows.owners,((2,1,2),(1,0,2),(0,1,3)))
        self.assertEqual(fixture(None)[0].total,3)

    def test_nonlocal_bytes_never_consumed_by_producer(self):
        rows, spans = fixture()
        b = RoutedBatch.from_rows(rows,spans,3)
        x = torch.tensor([[1.,2.],[2.,4.],[4.,8.]])
        q = torch.tensor([[64,127]]*3+[[12,-88]]*3,dtype=torch.int8)
        s = torch.tensor([8/127,4/127,2/127,float('nan'),float('inf'),-3.])
        (nq, ns), m = b.encode(spec('saturation'),x,(q,s),before_dispatch=True)
        self.assertEqual(m['changed'],3)
        self.assertTrue(torch.equal(q[3:],nq[3:]))
        self.assertTrue(torch.equal(s[3:].view(torch.int32),ns[3:].view(torch.int32)))
        self.assertTrue(torch.equal(s[:3]/256,ns[:3]))

    def test_missing_or_extra_rows_and_wrong_inverse(self):
        for n in (3,5,6.,7):
            with self.assertRaisesRegex(ValueError,'ALLOCATION'):
                fixture(n)
        for bad in ([0,2,0,1,0,0], [0,1,-2,0,1,0]):
            with self.assertRaisesRegex(ValueError,'DISPATCH_ORDER'):
                fixture(order=bad)

    def test_zero_local_assignments(self):
        ids = torch.tensor([[0,1]])
        spans = (Span('a',0,1),)
        rows = RoutedRows.from_dispatch(ids,ids,torch.tensor([0,1]),torch.tensor([0,0]),
            spans,experts=4,local_start=2,allocation=2)
        b = RoutedBatch.from_rows(rows,spans,1)
        self.assertEqual((b.slots,b.previous,b.total),((),(),2))
        pair = torch.zeros(2,3,dtype=torch.int8), torch.full((2,),float('nan'))
        out, m = b.encode(spec('saturation'),torch.ones(1,3),pair,before_dispatch=True)
        self.assertIs(out,pair)
        self.assertEqual((m['changed'],m['reason']),(0,'NO_LOCAL_ROWS'))


@dataclass
class Packet:
    hidden_states: object
    dynamic_scale: object
    group_list: object
    combine_metadata: object
    group_list_type: int=1


def operands():
    ids=torch.tensor([[1,3],[2,0],[1,2]])
    x=torch.tensor([[1.,2.,3.,4.],[2.,1.,0.,-3.],[8.,4.,2.,1.]],dtype=torch.bfloat16)
    token=Box(topk_ids=ids,hidden_states=x,routing=Box(pertoken_scale=None),
              quant=Box(dispatch_with_quant=True,is_mxfp=False))
    md=Box(expanded_row_idx=torch.tensor([0,2,-1,1,0,0]))
    proof=dict(spans=fixture()[1],md=md,plan=Box(local_order=[(2,1),(1,0),(0,1)]))
    q=torch.arange(24,dtype=torch.int8).reshape(6,4)
    s=torch.tensor([8/127,3/127,4/127,float('nan'),-5.,0.])
    out=Packet(q,s,torch.tensor([2,1]),md)
    obj=Box()
    for role in ('w13','w2'):
        setattr(obj,role+'_weight',torch.zeros((2,4,1),dtype=torch.int32))
        setattr(obj,role+'_weight_scale',torch.ones((2,4),dtype=torch.int64))
        setattr(obj,role+'_scale_bias',torch.ones((2,4)))
    return Box(experts=4,start=2,stop=4,module=obj,hidden=4),proof,token,out


class TwoProjectionCalls(unittest.TestCase):
    def test_dispatch_both_grouped_reads_and_exact_undo(self):
        for name in NAMES:
            site,proof,token,out=operands()
            m=site.module
            q,s=out.hidden_states,out.dynamic_scale
            before=q.clone()
            packet=RoutedInput(spec(contract(name)['mode']),site,proof,token,out,42,set())
            gate=packet.out
            down=torch.arange(24,dtype=torch.int8).reshape(6,4)
            original=down.clone()
            unit=s.clone()
            counts=out.group_list
            def first(**kw):
                self.assertTrue(torch.equal(kw['x'][3:],before[3:]))
                self.assertTrue(torch.equal(kw['x_scale'][3:].view(torch.int32),s[3:].view(torch.int32)))
                return down,unit
            params=dict(x=gate.hidden_states,x_scale=gate.dynamic_scale,group_list=counts,group_list_type=1,
                        dequant_mode=0,weight=[m.w13_weight],weight_scale=[m.w13_weight_scale],
                        weight_assist_matrix=[m.w13_scale_bias])
            packet.apply(first,(),params,True,lambda:42)
            self.assertTrue(torch.equal(before,q))
            with self.assertRaisesRegex(ValueError,'EP_READ_SEQUENCE'):
                packet.apply(first,(),params,True,lambda:42)
            def second(**kw):
                self.assertTrue(torch.equal(kw['x'][0][3:],original[3:]))
                self.assertTrue(torch.equal(kw['per_token_scale'][0][3:].view(torch.int32),unit[3:].view(torch.int32)))
                kw['x'][0].zero_()
                return [torch.zeros((6,4),dtype=torch.bfloat16)]
            packet.apply(second,(),dict(x=[down],weight=[m.w2_weight],bias=[m.w2_scale_bias],
                scale=[m.w2_weight_scale],per_token_scale=[unit],group_type=0,group_list=counts,
                group_list_type=1,split_item=2,output_dtype=torch.bfloat16),False,lambda:42)
            self.assertTrue(torch.equal(original,down))
            self.assertIsNone(packet.pending)
            a,b=packet.events
            self.assertEqual((a['valid'],b['valid']),(3,3))
            if contract(name)['mode']=='previous':
                self.assertEqual((a['restored'],b['restored']),(1,1))
            elif contract(name)['mode']=='transfer':
                self.assertEqual((a['changed'],b['changed']),(3,3))
            else:
                self.assertEqual((b['reason'],b['changed']),('FUSED_SOURCE_UNEXPOSED',0))

    def test_scale_uses_full_source_and_not_the_local_expert_count(self):
        from tools.service_validation.ep_input_review import shared_gate,peers
        from copy import deepcopy
        for single in (False, True):
            site,proof,token,out=operands()
            bounds=[1,2]
            if single:
                proof['spans']=(Span('a',0,3),)
                bounds=[3]
            q,s=out.hidden_states,out.dynamic_scale
            before=q.clone()
            domain=site.start,site.stop,[(0,i) for i in range(3)]
            packet=RoutedInput(spec('shared_int8'),site,proof,token,out,42,set(),domain=domain)
            m=site.module
            def read(**kw):
                self.assertTrue(torch.equal(kw['x'][3:],before[3:]))
                self.assertTrue(torch.equal(kw['x_scale'][3:].view(torch.int32),s[3:].view(torch.int32)))
                if single:
                    self.assertIs(kw['x'],q)
                else:
                    self.assertTrue(torch.equal(kw['x_scale'][:3],torch.full((3,),8/127)))
                return q.clone(),s.clone()
            packet.apply(read,(),dict(x=packet.out.hidden_states,x_scale=packet.out.dynamic_scale,
                    group_list=out.group_list,group_list_type=1,dequant_mode=0,
                    weight=[m.w13_weight],weight_scale=[m.w13_weight_scale],
                    weight_assist_matrix=[m.w13_scale_bias]),True,lambda:42)
            e,=packet.events
            self.assertEqual(shared_gate(e,3,bounds),not single)
            self.assertTrue(torch.equal(q,before))
            r=dict(step=1,layer=0,physical=0,rows=3,mapping='direct',k=2,allocation=6,
                   ids=token.topk_ids.tolist(),local=3,reads=[e])
            peers([r],[deepcopy(r)],shared=True)
            wrong=deepcopy(r)
            wrong['reads'][0]['domains'][0]['scale_bits']=42
            with self.assertRaisesRegex(ValueError,'EP_SCALE_PEER'):
                peers([r],[wrong],shared=True)
            with self.assertRaisesRegex(ValueError,'EP_SOURCE_BATCH'):
                shared_gate(e,3,[1,1,1])

    def test_multi_request_profile_has_separate_scope(self):
        from unittest.mock import patch
        import os
        from dcatpfi_tools.service_dedicated_worker import ep_inputs,scope
        from dcatpfi_tools.service_dedicated_single import trial_capacity
        from dcatpfi_tools.service_ep_inputs import BATCHED
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='v41-batched-routed',
                        DCAT_DEDICATED_DP='isolated-v41-1x2'):
            self.assertTrue(ep_inputs())
            self.assertEqual((trial_capacity(False),scope()),(8,BATCHED))
            name,=set(BATCHED)-set(NAMES)
            self.assertEqual(contract(name,batched=True)['mode'],'shared_int8')
            with self.assertRaisesRegex(ValueError,'EP_TEMPORARY_ONLY'):
                contract(name)
            os.environ['DCAT_DEDICATED_TASK']='v41-ep-inputs'
            self.assertEqual((trial_capacity(False),scope()),(1,NAMES))

    def test_prequantized_alias_wrong_dispatch(self):
        site,proof,token,out=operands()
        packet=lambda protected: RoutedInput(spec('transfer'),site,proof,token,out,42,protected)
        with self.assertRaisesRegex(ValueError,'ALIAS'):
            packet({storage(out.hidden_states)})
        token.routing.pertoken_scale=torch.tensor([1.])
        with self.assertRaisesRegex(ValueError,'INPUT_SOURCE'):
            packet(set())
        token.routing.pertoken_scale=None
        proof['plan'].local_order=[]
        with self.assertRaisesRegex(ValueError,'COUNT_DOMAIN'):
            packet(set())

    def test_rank_ownership_proof_before_arm(self):
        plan=dict(adapter=ADAPTER,filter=FILTER,experts=4,layers=1,required='AllGather/count',
                  k=2,partial_scope=True,artifact='development_dummy',
                  paths=['m.0.mlp.experts.routed_experts'],**contract(NAMES[0]))
        sites=[dict(dispatch=plan,rank=i,site='m.'+FILTER['module_glob'],method=METHOD,
                    tp=[0,1],ep=[0,1],witness=str(i),ticket='t'+str(i),
                    ownership=dict(start=i*2,stop=i*2+2,order='contiguous')) for i in range(2)]
        verify_group(sites,[0,1])
        replies=[dict(rank=i,unmodified=dict(count=7,bytes=42,packed_count=2,packed_byte_check=False,
                packed_layout='d'*64,sha256='a'*64,rank=i,ticket=r['ticket'],owner=r['ownership']))
                for i,r in enumerate(sites)]
        check=lambda rows:prepared_shards(rows,dict(zip(('0','1'),sites)),[0,1])
        self.assertTrue(check(replies))
        self.assertFalse(check(replies[:1]))
        self.assertFalse(check(replies[::-1]))
        replies[1]['unmodified']['ticket']=sites[0]['ticket']
        self.assertFalse(check(replies))
        with self.assertRaisesRegex(ValueError,'EP_SHARD'):
            verify_group([sites[0],dict(sites[1],ownership=sites[0]['ownership'])],[0,1])

class Review(unittest.TestCase):
    def test_same_counts_cannot_replace_real_dispatch(self):
        from fault_injection.b3.environment import fingerprint
        from tools.service_validation.ep_input_review import local_rows, peers
        ids=[[1,3],[2,0],[1,2]]
        order=[0,2,-1,1,0,0]
        r=dict(ids=ids,expanded=order,step=0,k=2,layer=3,physical=0,allocation=6,
            rows=3,assignment=fingerprint(ids),local=3,mapping='replay_cursor',adjacent=1,
            order=fingerprint(((2,1),(1,0),(0,1))),return_index=fingerprint(order),counts=[2,1])
        self.assertEqual(local_rows(r,2,4,4),3)
        self.assertEqual(local_rows(r,2,4,4,[1,2]),3)
        self.assertEqual(local_rows(dict(r,adjacent=0),2,4,4,[2,1]),3)
        with self.assertRaisesRegex(ValueError,'EP_PREVIOUS'):
            local_rows(r,2,4,4,[2,1])
        with self.assertRaisesRegex(ValueError,'EP_WIDTHS'):
            local_rows(r,2,4,4,[1,1])
        wrong=[0,2,0,1,0,1]
        with self.assertRaisesRegex(ValueError,'EP_ORDER'):
            local_rows(dict(r,expanded=wrong,return_index=fingerprint(wrong)),2,4,4)
        with self.assertRaisesRegex(ValueError,'EP_PREVIOUS'):
            local_rows(dict(r,adjacent=2),2,4,4)
        for bad in (dict(layer=0),dict(physical=3),dict(local=4),dict(ids=ids[::-1])):
            with self.assertRaisesRegex(ValueError,'EP_PEER'):
                peers([r],[dict(r,**bad)])

class RoutedAttachment(unittest.TestCase):
    """Run installed Session.attach end-to-end with owned CPU stand-ins."""
    def test_resolved_sites_install_and_unwind(self):
        from unittest.mock import patch
        from dcatpfi_tools.service_ep_inputs import Session
        from fault_injection.b3.service_reader_bindings import GMM, GMM_GATE

        def op(x):
            return x

        native = Box(npu_dequant_swiglu_quant=op, **{GMM_GATE: op})
        ops = Box(npu_quant_matmul=op, npu_moe_token_unpermute=op, **{GMM: op})
        runner = Box(execute_model=op, _prepare_inputs=op)
        run = Box(forward=op, _maybe_reduce_shared_expert_output=op)
        ctl = Box(_prepare_execution_input=op, _prepare_gate_up_input=op, forward=op)
        mod = Box(_select_experts=op)
        disp = Box(token_dispatch=op, token_combine=op)
        comm = Box(token_dispatcher=disp, finalize=op)
        path = 'layers.0.mlp.experts.routed_experts'
        cache = Box(revoked=False, epoch='boot', digest='manifest',
                    pins={('experts',0): Box(path=path, methods=[mod], split='local')})
        name = next(n for n in NAMES if RECIPES[n].mode=='saturation')
        scope = Box(name=name, epoch=cache.epoch, manifest=cache.digest, ticket='single',
                    physical=[(path, (('experts',0,'local'),))], separate=())
        inv = Box(runner=runner, ops=ops, identity=dict(rank=0), epoch=cache.epoch,
                  links=({0:Box()}, {0:run}, {0:ctl}), replay_plan=None, cache=cache,
                  extra=Box(), sites={0:Box(module=mod, comm=comm)}, dispatchers={id(disp):disp},
                  current=lambda s: self.assertIs(s,scope))
        target = Box(inventory=inv, scope=scope)
        inv.targets = {name:target}
        watched = [(o, k, v) for o in (runner,run,ctl,mod,disp,ops,native,comm)
                   for k,v in vars(o).items() if callable(v)]
        watched.append((torch,'_foreach_add',torch._foreach_add))
        with patch.object(torch.ops,'_C_ascend',native):
            session = Session(runner,target,ops,RECIPES[name],measure=False)
            self.addCleanup(session.detach)
            for _ in range(2):
                session.attach()
                try:
                    self.assertEqual(len(session.pins),len(watched))
                    self.assertTrue(all(getattr(o,k) is not v for o,k,v in watched))
                    # No active logical layer means no change or extra invocation.
                    self.assertEqual(getattr(ops,GMM)(123),123)
                    self.assertEqual(getattr(native,GMM_GATE)(234),234)
                    self.assertEqual(ops.npu_moe_token_unpermute(345),345)
                finally:
                    session.detach()
                self.assertTrue(all(getattr(o,k) is v for o,k,v in watched))
            with patch.object(ops, GMM, None):
                with self.assertRaisesRegex(ValueError,'D032_BUSY'):
                    session.attach()
                self.assertIsNone(getattr(ops,GMM))
            self.assertFalse(session.pins)
            self.assertTrue(all(getattr(o,k) is v for o,k,v in watched))

class RoutedRecipe(unittest.IsolatedAsyncioTestCase):
    async def test_single_v1_reader_recipe_uses_its_validated_plan(self):
        import os
        from unittest.mock import patch
        from dcatpfi_tools.service_dedicated import PairedControl
        from dcatpfi_tools.service_control import site_recipe
        from dcatpfi_tools.service_ep_inputs import reader_plan
        from dcatpfi_tools.service_dedicated_worker import grouped, projection_adapter

        name=NAMES[0]
        site='m.'+FILTER['module_glob']
        plan=dict(adapter=ADAPTER,filter=FILTER,experts=4,layers=2,required='AllGather/count',
                  k=2,partial_scope=True,artifact='development_dummy',
                  paths=[f'm.{i}.mlp.experts.routed_experts' for i in range(2)],**contract(name))
        records={str(i):dict(dispatch=plan,rank=i,site=site,method=METHOD,tp=[0,1],ep=[0,1],
                             witness=str(i),ticket='t'+str(i),
                             ownership=dict(start=i*2,stop=i*2+2,order='contiguous')) for i in range(2)}

        async def resolve(names):
            self.assertEqual(names,[name])
            return {name:dict(site=site,discovery=records)}

        with patch.dict(os.environ,DCAT_DEDICATED_TASK='v41-ep-inputs',
                         DCAT_DEDICATED_DP='isolated-v41-1x2'):
            self.assertFalse(grouped())
            self.assertEqual(projection_adapter().ADAPTER,ADAPTER)
            ctl=Box(current=None,pinned=None,grouped=False,routed_inputs=True,
                    single=True,members=[0,1],d=Box(resolve=resolve))
            selected=(await PairedControl.resolve(ctl,[name]))[name]
            ident={'runtime':{'model_role':'index_query'}}
            a=site_recipe(ctl,name,ident,selected)
            self.assertEqual(a['consumer'],'grouped_matmul_swiglu_quant_v2,npu_grouped_matmul')
            self.assertEqual(a['reader_bindings']['w13'],['grouped_matmul_swiglu_quant_v2']*2)
            self.assertEqual(a['consumer_role'],'quantized_product')
            ctl.pinned=selected
            ctl.current=dict(site=site)
            self.assertEqual(a,site_recipe(ctl,name,ident,ctl.current))
            with self.assertRaisesRegex(RuntimeError,'SERVICE_READER_SCOPE'):
                site_recipe(ctl,name,ident,dict(site=site))
            for wrong in (dict(layers=1),dict(adapter='legacy'),dict(required='MC2')):
                with self.assertRaisesRegex(ValueError,'EP_READER_PLAN'):
                    reader_plan(dict(plan,**wrong))
            ctl.current=None
            records['1']['dispatch']=dict(plan,required='MC2')
            with self.assertRaisesRegex(ValueError,'EP_SHARD'):
                await PairedControl.resolve(ctl,[name])
