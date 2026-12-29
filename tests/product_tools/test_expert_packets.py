"""Routed production tests use interleaved sequences and actual inverse dispatch slots."""
import unittest
from dataclasses import replace

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_expert_packets import RoutedBatch
from fault_injection.b3.service_projection_grouped import RoutedRows
from fault_injection.b3.service_worker import RECIPES


def recipe(mode):
    x, = [s for s in RECIPES.values() if getattr(s,'mode',None) == mode]
    return x


def routed(single=False):
    ids = torch.tensor([[0,1], [2,0], [1,2], [0,1], [1,2]])
    # Physical order by expert: 1,0,3 | 4,3,2,0 | 4,1,2.
    expanded = torch.tensor([1,6, 8,0, 5,9, 2,4, 3,7])
    spans = (Span('first',0,2),)
    if not single:
        spans += (Span('second',3,5),)
    rows = RoutedRows.from_dispatch(ids,ids,expanded,torch.tensor([3,4,3]),spans,
                                    experts=3,local_start=0)
    return rows, spans


class Packets(unittest.TestCase):
    def setUp(self):
        rows,self.spans=routed()
        self.record=rows
        self.batch=RoutedBatch.from_rows(rows,self.spans,5)
        self.x=torch.tensor([[-1.,.26],[3.,1.2],[float('nan'),0.],[8.,-4.],[100.,7.]])
        self.s=torch.tensor([3.,1.,8.,100.,8.,float('nan'),1.,100.,3.,float('nan')])/127
        self.dest=torch.tensor([1,0,3,4,3,2,0,4,1,2])
        self.raw=torch.round(self.x[self.dest]/self.s[:,None]).to(torch.int8)
        self.raw[[5,9]]=-99

    def check_unchanged(self,original,received):
        for q,s in (original,received):
            self.assertTrue(torch.all(q[[5,9]]==-99))
            self.assertTrue(torch.equal(s[[5,9]].view(torch.int32),original[1][[5,9]].view(torch.int32)))

    def test_shared_members_are_requests_not_routed_copies(self):
        single,spans=routed(True)
        batch=RoutedBatch.from_rows(single,spans,5)
        pair=self.raw,self.s
        result,m=batch.encode(recipe('shared_int8'),self.x,pair,before_dispatch=True)
        self.assertIs(result,pair)
        self.assertEqual((m['reason'],m['members'],m['changed']),('NOT_CO_SCHEDULED',1,0))
        original=self.raw.clone(),self.s.clone()
        result,m=self.batch.encode(recipe('shared_int8'),self.x,pair,before_dispatch=True)
        self.assertEqual(m['members'],2)
        self.assertIsNone(m['reason'])
        self.assertEqual(m['scales'],6)
        for slot in self.batch.slots:
            self.assertAlmostEqual(result[1][slot].item(),100/127)
            self.assertTrue(torch.equal(result[0][slot],(self.x[self.dest[slot]]/(100/127)).round().to(torch.int8)))
        self.assertTrue(torch.equal(self.raw,original[0]))
        self.assertTrue(torch.equal(self.s.view(torch.int32),original[1].view(torch.int32)))
        self.check_unchanged(pair,result)

    def test_keep_actual_post_activation_rows(self):
        # Different experts for a single token have different emitted vectors.
        y=self.x[self.dest].clone()
        y[:,0]+=torch.arange(len(y))/10
        s=y.abs().amax(1,keepdim=True)/127
        q=(y/s).round().to(torch.int8)
        q[[5,9]]=-99
        for mode in ('saturation','requant','requant_scale','floor_fixed'):
            result,m=self.batch.encode(recipe(mode),y,(q,s),before_dispatch=False)
            self.assertGreater(m['codes'],0)
            self.check_unchanged((q,s),result)
            for slot in self.batch.slots:
                step=s[slot]
                if mode=='saturation':
                    step=step/256
                if mode=='requant_scale':
                    step=step*64
                x=y[slot]*(256 if mode=='requant' else 1)
                ref=x/step
                ref=ref.floor() if mode=='floor_fixed' else ref.round()
                self.assertTrue(torch.equal(ref.clamp(-128,127).to(torch.int8),result[0][slot]))
                self.assertTrue(torch.equal(result[1][slot],step))

    def test_previous_is_same_expert_and_same_sequence(self):
        self.assertEqual(self.batch.previous,((0,1),(3,4)))
        rows,spans=routed(True)
        self.assertEqual(RoutedBatch.from_rows(rows,spans,5).previous,((0,1),))
        self.assertEqual(RoutedBatch.from_rows(rows,(Span('a',0,1),Span('b',1,2)),5).previous,())
        with self.assertRaisesRegex(ValueError,'OUTSIDE'):
            RoutedBatch.from_rows(rows,(Span('moved',1,3),),5)
        with self.assertRaisesRegex(ValueError,'DEST'):
            RoutedBatch.from_rows(replace(rows,indices=(0,0,1,1)),spans,5)

    def test_no_guess_for_opaque_or_unstable_source(self):
        with self.assertRaisesRegex(ValueError,'LAYOUT'):
            self.batch.encode(recipe('saturation'),self.x,(self.raw,self.s),before_dispatch=False)
        x=self.x.clone()
        x[1,0]=float('inf')
        with self.assertRaisesRegex(ValueError,'INVALID_ACTIVE'):
            self.batch.encode(recipe('saturation'),x,(self.raw,self.s),before_dispatch=True)
        with self.assertRaisesRegex(ValueError,'MODE'):
            self.batch.encode(recipe('transfer'),self.x,(self.raw,self.s),before_dispatch=True)

    def test_restore_in_place_when_a_consumer_throws(self):
        from fault_injection.b3.service_expert_packets import previous_call
        q = torch.arange(80,dtype=torch.int8).reshape(10,8)
        ref = q.clone()
        seen = []
        def consumer():
            seen.append(q.clone())
            raise LookupError('reader failed')
        with self.assertRaisesRegex(LookupError,'reader failed'):
            previous_call(consumer,self.batch,q,ref,stream=3,current_stream=lambda:3)
        self.assertTrue(torch.equal(ref,q))
        expected=ref.clone()
        expected[0]=ref[1]
        expected[3]=ref[4]
        self.assertEqual(len(seen),1)
        self.assertTrue(torch.equal(expected,seen[0]))
        with self.assertRaisesRegex(ValueError,'ROUTED_BUFFER'):
            previous_call(consumer,self.batch,q[1:],ref[1:],stream=3,current_stream=lambda:3)
        self.assertEqual(len(seen),1)

    def test_terminal_scratch_overwrite_and_exception(self):
        from fault_injection.b3.service_expert_packets import previous_call
        for scenario in ('ok','raise','alias','stream','moved','normal_reader'):
            with self.subTest(scenario=scenario):
                q=torch.arange(80,dtype=torch.int8).reshape(10,8)
                ref=q.clone()
                expected=q.clone()
                expected[[0,3]]=ref[[1,4]]
                address=q.data_ptr()
                stream=[2]
                calls=[]
                def consume():
                    self.assertEqual(address,q.data_ptr())
                    self.assertTrue(torch.equal(q,expected))
                    calls.append(True)
                    q.fill_(-77)
                    if scenario=='raise':
                        raise LookupError('failed')
                    if scenario=='moved':
                        q.set_(torch.full_like(q,11))
                    if scenario=='stream':
                        stream[0]=3
                    return [q if scenario=='alias' else q.float()]
                def invoke():
                    return previous_call(consume,self.batch,q,ref,stream=2,
                                         current_stream=lambda:stream[0],
                                         terminal_skip=None if scenario=='normal_reader' else
                                         (lambda:self.fail('must use original address')))
                if scenario=='ok':
                    self.assertEqual(invoke()[1],2)
                elif scenario in ('stream','moved','normal_reader'):
                    with self.assertRaises(RuntimeError):
                        invoke()
                    self.assertFalse(torch.equal(q,ref))
                else:
                    with self.assertRaises(ValueError if scenario=='alias' else LookupError):
                        invoke()
                if scenario in ('ok','raise','alias'):
                    self.assertEqual(address,q.data_ptr())
                    self.assertTrue(torch.equal(q,ref))
                self.assertEqual(calls,[True])

    def test_terminal_skip_cannot_borrow_any_row(self):
        from fault_injection.b3.service_expert_packets import previous_call
        for batch in (self.batch,replace(self.batch,previous=())):
            q=torch.zeros((10,8),dtype=torch.int8)
            v=q._version
            result,changed=previous_call(lambda:self.fail('unexpected original read'),
                              batch,q,q.clone(),stream=1,current_stream=lambda:1,
                              terminal_skip=lambda:'same bytes')
            self.assertEqual((result,changed,q._version),('same bytes',0,v))

    def test_issued_pair_must_be_consumed_once_at_the_same_storage(self):
        from fault_injection.b3.service_expert_packets import Emission
        entry=Emission(self.batch,recipe('requant_scale'),self.x,(self.raw,self.s),before_dispatch=True)
        q,s=entry.pair
        with self.assertRaisesRegex(ValueError,'ROUTED_ARGUMENT'):
            entry.accept(q.clone(),s)
        with self.assertRaisesRegex(ValueError,'ROUTED_ARGUMENT'):
            entry.accept(q,self.s)
        self.assertTrue(entry.accept(q,s)['changed'])
        with self.assertRaisesRegex(ValueError,'ROUTED_ARGUMENT'):
            entry.accept(q,s)

    def test_fused_packed_dispatch_and_real_consumer(self):
        from dataclasses import make_dataclass
        from types import SimpleNamespace as NS
        from fault_injection.b3.service_expert_reads import ExpertCall
        from fault_injection.b3.service_expert_binding import ACTIVATIONS
        self.assertEqual(len(ACTIVATIONS),6)
        output = make_dataclass('Token',['hidden_states','dynamic_scale','group_list',
                                'group_list_type','combine_metadata'],frozen=True,slots=True)
        cfg = NS()
        for role in ('w13','w2'):
            width = 16 if role=='w13' else 8
            setattr(cfg,role+'_weight',torch.zeros((3,8,width//8),dtype=torch.int32))
            shape = (3,width) if role=='w13' else (3,1,width)
            setattr(cfg,role+'_weight_scale',torch.ones(shape,dtype=torch.int64))
            setattr(cfg,role+'_scale_bias',torch.ones((3,width)))
        src=self.x.repeat(1,4)
        routing=NS(expert_map=None,global_redundant_expert_num=0,apply_router_weight_on_input=False,
                   pertoken_scale=None)
        inp=NS(layer=cfg,topk_ids=torch.tensor([[0,1],[2,0],[1,2],[0,1],[1,2]]),
               topk_weights=torch.ones(5,2),hidden_states=src,routing=routing)
        site=NS(module=cfg,scheme=object(),fused=True,k=2,hidden=8,local=8,experts=3)
        md=NS(topk_weights=inp.topk_weights,expanded_row_idx=torch.tensor([1,6,8,0,5,9,2,4,3,7]))
        for name in ACTIVATIONS:
            with self.subTest(name=name):
                spec=RECIPES[name]
                init=self.raw.repeat(1,4)
                raw=output(init.clone(),self.s.clone(),torch.tensor([3,4,3]),1,md)
                step=ExpertCall(site,inp,site.scheme,self.spans,spec,3)
                routed=step.dispatched(inp,raw)
                mlp=NS(layer=cfg,hidden_states=routed.hidden_states,dynamic_scale=routed.dynamic_scale,
                       group_list=routed.group_list,group_list_type=1,lora_context=None)
                step.compute(mlp,site.scheme)
                seen=[]
                def w13(**kwargs):
                    seen.append((kwargs['x'].clone(),kwargs['x_scale'].clone()))
                    return init.clone(),self.s.clone()
                kw=dict(x=routed.hidden_states,x_scale=routed.dynamic_scale,
                        weight=[cfg.w13_weight],weight_scale=[cfg.w13_weight_scale],
                        weight_assist_matrix=[cfg.w13_scale_bias],dequant_mode=0,
                        group_list=mlp.group_list,group_list_type=1)
                q,s=step.read(w13,(),kw,True,lambda:3)
                def w2(**kwargs):
                    seen.append((kwargs['x'][0].clone(),kwargs['per_token_scale'][0].clone()))
                    self.assertEqual(kwargs['x'][0].data_ptr()==q.data_ptr(),spec.mode=='previous')
                    kwargs['x'][0].fill_(-77)
                    return [torch.ones((10,8),dtype=torch.bfloat16)]
                kw=dict(x=[q],per_token_scale=[s],weight=[cfg.w2_weight],scale=[cfg.w2_weight_scale],
                        bias=[cfg.w2_scale_bias],split_item=2,group_type=0,output_dtype=torch.bfloat16,
                        group_list=mlp.group_list,group_list_type=1)
                result,=step.read(w2,(),kw,False,lambda:3)
                step.finish_mlp(result)
                step.combine(result,md)
                final=result[:5]
                step.combined(final)
                e1,e2=step.finish(NS(routed_out=final))
                if spec.mode=='previous':
                    self.assertEqual(e2['restored_packet_bytes'],q.numel())
                else:
                    self.assertEqual(e2['private_code_bytes'],q.numel())
                    self.assertTrue(e2['private_code_changed'])

                self.assertTrue(torch.equal(init,raw.hidden_states) and torch.equal(init,q))
                self.assertTrue(torch.equal(self.s.view(torch.int32),raw.dynamic_scale.view(torch.int32)))
                if spec.mode=='previous':
                    expected=init.clone()
                    expected[0]=init[1]
                    expected[3]=init[4]
                    self.assertTrue(all(torch.equal(x,expected) for x,_ in seen))
                    self.assertEqual(e1['restored'],e1['changed'])
                    self.assertGreater(e2['restored'],0)
                else:
                    self.assertIsNot(routed,raw)
                    self.assertEqual(e2['reason'],'FUSED_SOURCE_UNEXPOSED')
                    self.assertTrue(torch.equal(seen[1][0],init))
                    self.assertTrue(torch.equal(seen[0][0],routed.hidden_states))
                    self.assertGreater(e1['codes'],0)
                    self.assertEqual(e2['changed'],0)

class Reference(unittest.TestCase):
    def test_separate_operand_and_stream(self):
        from fault_injection.b3.service_group_reference import observe
        s=torch.tensor([.125,float('nan')])
        q=torch.tensor([[-2,1],[3,5]],dtype=torch.int8)
        calls=[]
        def change(x):
            calls.append(x)
            x.bitwise_xor_(-128)
            return x
        it=iter((3,5))
        out,d=observe(change,(q,),{},q,s,lambda:next(it))
        self.assertIs(out,q)
        self.assertFalse(d['stream_same'])
        self.assertEqual(d['codes']['add128'],4)
        self.assertFalse(d['device_codes'])
        self.assertEqual(d['scale']['changed'],0)
        self.assertTrue(d['device_scale'])
        self.assertEqual(len(calls),1)

    def test_reference_only_once_restores_wrappers(self):
        import tempfile,json
        from types import SimpleNamespace as NS
        from pathlib import Path
        from unittest.mock import patch
        from fault_injection.b3.service_group_reference import GroupReference
        q=torch.ones((4,8),dtype=torch.int8)
        s=torch.ones(4)
        layer=NS(w2_weight=torch.ones((3,8,1),dtype=torch.int32),
                 w2_weight_scale=torch.ones((3,1,8),dtype=torch.int64),
                 w2_scale_bias=torch.ones((3,8)))
        site=NS(module=layer,local=8,path='w2',layer=0)
        calls=[]
        def op(**kw):
            self.assertIs(kw['x'][0],q)
            self.assertIs(kw['per_token_scale'][0],s)
            calls.append(True)
            return [q.float()]
        ops=NS(npu_grouped_matmul=op)
        def forward(batch):
            return ops.npu_grouped_matmul(weight=[layer.w2_weight],bias=[layer.w2_scale_bias],
                   scale=[layer.w2_weight_scale],x=[q],per_token_scale=[s],group_list_type=1)
        runner=NS(execute_model=forward)
        inv=NS(identity=dict(rank=0,boot='startup'),ops=ops,runner=runner,layers=[site])
        with tempfile.TemporaryDirectory() as td, patch(
                'fault_injection.b3.service_group_reference._stream',return_value=42):
            root=Path(td)
            watch=GroupReference(inv,root)
            watch.attach()
            batch=NS(total_num_scheduled_tokens=2)
            runner.execute_model(batch)
            self.assertEqual(watch.records,[])
            (root/'observe-next').touch()
            runner.execute_model(batch)
            self.assertIs(ops.npu_grouped_matmul,op)
            self.assertIs(runner.execute_model,forward)
            runner.execute_model(batch)
            proof=json.loads((root/'gmm-read-0').read_bytes())
            self.assertEqual(len(calls),3)
            self.assertEqual((len(proof['reads']),proof['injections'],proof['pins']),(1,0,0))
            self.assertEqual(proof['reads'][0]['codes']['changed'],0)
            (root/'permit.json').touch()
            with self.assertRaisesRegex(ValueError,'ALREADY_ATTACHED'):
                GroupReference(inv,root).attach()
