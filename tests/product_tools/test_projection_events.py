"""Numerical reference cases for real production relationships. CPU only."""
import unittest
from types import SimpleNamespace as NS

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_projection_events import ProductionStep, Edge
from fault_injection.b3.service_worker import RECIPES


def layer():
    return NS(weight=torch.tensor([[1,2],[3,4]],dtype=torch.int8),
              weight_scale=torch.tensor([1.,.25]).bfloat16())


def qmm(x1,x2,scale,*,pertoken_scale):
    return x1.float().matmul(x2.float()) * scale.float() * pertoken_scale.reshape(-1,1)


def dq(x):
    scale=x.abs().amax(dim=1)/127
    return (x/scale[:,None]).round().to(torch.int8),scale


class Producers(unittest.TestCase):
    def setUp(self):
        self.x=torch.tensor([[1.,-.21],[2.,.19],[1000.,-400.],[16.,-.25]])
        self.spans=(Span('a',0,2),Span('b',3,4))
        self.a,self.b,self.c=layer(),layer(),layer()
        self.modules={'A':self.a,'B':self.b,'C':self.c}
        self.edges=(Edge('A',self.a,4),Edge('B',self.b,2))
        self.raw=dq(self.x)

    def case(self, mode='shared_int8'):
        return ProductionStep(next(r for r in RECIPES.values() if r.mode==mode),self.modules,measure=True)

    def read(self,step,path,packet,rows,op=qmm,stream=1):
        w=self.modules[path]
        return step.consume(path,stream,op,packet[0][:rows],w.weight,w.weight_scale,
                            pertoken_scale=packet[1][:rows])

    def test_saturation_common_prefix_keeps_padding_bits_and_reader_counts(self):
        spec=next(r for r in RECIPES.values() if r.mode=='saturation')
        x=torch.tensor([[127.,-1.],[2.5/256,127.],[3.5/256,127.],[float('nan'),0.]])
        spans=(Span('a',0,1),Span('b',1,3))
        edges=self.edges[0],Edge('B',self.b,3)
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for column in (False,True):
                codes,scales=dq(x)
                if column:
                    scales=scales[:,None]
                original=codes.clone(),scales.view(torch.int32).clone()
                result=[]
                for compact in (False,True):
                    step=ProductionStep(spec,self.modules,measure=True,contiguous_saturation=compact)
                    pair=step.produce(x.to(dtype),(codes,scales),spans,edges,1)
                    self.assertNotEqual(pair[0].data_ptr(),codes.data_ptr())
                    self.assertNotEqual(pair[1].data_ptr(),scales.data_ptr())
                    self.read(step,'A',pair,4)
                    self.read(step,'B',pair,3)
                    result.append((pair,step.finish(),step.readbacks))
                self.assertEqual(result[0][1:],result[1][1:])
                self.assertEqual(result[1][2]['B'],dict(valid=3,physical=3,changed=3,members=2))
                for left,right in zip(result[0][0],result[1][0]):
                    self.assertTrue(torch.equal(left.view(torch.uint8),right.view(torch.uint8)))
                self.assertTrue(torch.equal(codes,original[0]))
                self.assertTrue(torch.equal(scales.view(torch.int32),original[1]))

    def test_saturation_rejects_unsafe_prefix_before_delivery(self):
        spec=next(r for r in RECIPES.values() if r.mode=='saturation')
        for issue in ('gap','short','alias','underflow','invalid'):
            step=ProductionStep(spec,self.modules,contiguous_saturation=True)
            spans=self.spans if issue=='gap' else (Span('a',0,1),Span('b',1,2))
            edges=self.edges if issue!='short' else (self.edges[0],Edge('B',self.b,1))
            q,s=dq(self.x)
            if issue=='underflow': s[1]=1e-45
            if issue=='invalid': s[1]=float('inf')
            if issue=='alias': s=self.x.view(-1)[:4]
            reason=dict(alias='ALIAS',underflow='INVALID_SCALE',invalid='INVALID_ACTIVE_VALUES')
            with self.subTest(issue=issue), self.assertRaisesRegex(ValueError,reason.get(issue,'PREFIX_DOMAIN')):
                step.produce(self.x,(q,s),spans,edges,1)
            self.assertFalse(step.pending or step.consumed)
            self.assertEqual(step.events['failed'],1)

    def test_interleaved_and_shared_prefix(self):
        step=self.case()
        ab=step.produce(self.x,self.raw,self.spans,self.edges,1)
        self.assertEqual(ab[1].tolist(),[torch.tensor(m/127).item() for m in [16,16,1000,16]])
        self.assertTrue(torch.equal(ab[0][2],self.raw[0][2]))
        self.assertTrue(torch.equal(self.raw[0],dq(self.x)[0]))
        c=step.produce(self.x,self.raw,(Span('a',0,2),),(Edge('C',self.c,4),),2)
        self.assertIs(c[0],self.raw[0])
        self.assertIs(c[1],self.raw[1])
        self.read(step,'C',c,4,stream=2)
        self.read(step,'A',ab,4)
        out=self.read(step,'B',ab,2)
        reference=(self.x[:2]*127/16).round().float() @ self.b.weight.float()
        self.assertTrue(torch.allclose(out,reference*self.b.weight_scale.float()*(16/127)))
        info=step.finish()
        self.assertEqual(info['events'],dict(producers=2,declared_reads=3,readers=3,valid_rows_read=7,
                          changed_reads=2,closed_producers=2,NOT_CO_SCHEDULED=1))
        self.assertFalse(step.pending or info['not_triggered'])

    def test_each_production_rule(self):
        for mode in ('saturation','requant_scale','requant','floor_fixed'):
            with self.subTest(mode=mode):
                step=self.case(mode)
                codes,scales=step.produce(self.x,self.raw,self.spans,self.edges,1)
                ref_codes,ref_scales=dq(self.x)
                valid=[0,1,3]
                if mode=='saturation':
                    ref_scales[valid]/=256
                if mode=='requant_scale':
                    ref_scales[valid]*=64
                normalized=self.x[valid]/ref_scales[valid,None]
                if mode=='requant':
                    normalized*=256
                value=normalized.floor() if mode=='floor_fixed' else normalized.round()
                ref_codes[valid]=value.clamp(-128,127).to(torch.int8)
                self.assertTrue(torch.equal(ref_codes,codes) and torch.equal(scales,ref_scales))
                self.read(step,'A',(codes,scales),4)
                self.read(step,'B',(codes,scales),2)
                self.assertEqual(step.finish()['not_triggered'],['C'])

    def test_actual_consumer_must_see_same_pair(self):
        for bad in ('prefix','other_code','other_scale','unexpected','changed','stale','stream'):
            with self.subTest(bad=bad):
                self.setUp()
                step=self.case()
                q,s=step.produce(self.x,self.raw,self.spans,self.edges,1)
                if bad=='other_code': q=q.clone()
                if bad=='other_scale': s=s.clone()
                if bad=='changed': q[0,0]=0
                if bad=='stale': self.b.weight=self.b.weight.clone()
                with self.assertRaisesRegex(ValueError,'PROJECTION_EVENT'):
                    self.read(step,'C' if bad=='unexpected' else 'B',(q,s),1 if bad=='prefix' else 2,
                              stream=2 if bad=='stream' else 1)
                self.assertEqual(step.events['failed'],1)
                self.assertFalse(step.pending or step.consumed)

    def test_repeat_missed_and_failed_consumer(self):
        calls=[]
        def err(*args,**kwargs):
            calls.append(1)
            raise RuntimeError('reader')
        for bad in ('duplicate','reader','missed','interlaced'):
            step=self.case()
            ab=step.produce(self.x,self.raw,self.spans,self.edges,1)
            with self.assertRaises((ValueError,RuntimeError)):
                if bad=='missed':
                    step.finish()
                elif bad=='interlaced':
                    step.produce(self.x,self.raw,self.spans,self.edges,1)
                else:
                    self.read(step,'A',ab,4,err if bad=='reader' else qmm)
                    self.read(step,'A',ab,4)
            self.assertEqual(step.events['failed'],1)
            self.assertFalse(step.pending)
            with self.assertRaisesRegex(ValueError,'CLOSED'):
                step.finish()
        self.assertEqual(calls,[1])

    def test_finite_active_values_and_bitwise_padding(self):
        step=self.case('saturation')
        self.x[2,0]=torch.nan
        self.raw[1][2]=torch.nan
        pair=step.produce(self.x,self.raw,self.spans,self.edges,1)
        step.outside(*self.raw)
        self.read(step,'A',pair,4)
        self.read(step,'B',pair,2)
        step.finish()
        for mode in ('shared_int8','saturation','requant_scale','requant','floor_fixed'):
            step=self.case(mode)
            with self.assertRaisesRegex(ValueError,'INVALID_ACTIVE_VALUES'):
                step.produce(self.x,self.raw,[Span('a',0,4)],self.edges,1)

    def test_unplanned_reader_detects_prefix_alias(self):
        step=self.case()
        q,s=step.produce(self.x,self.raw,self.spans,self.edges,1)
        self.read(step,'A',(q,s),4)
        with self.assertRaisesRegex(ValueError,'UNDECLARED_READER'):
            step.outside(q[1:3],None)
        self.assertFalse(step.pending)
        self.assertEqual(step.events['failed'],1)

    def test_unplanned_use_after_last_read_and_storage_release(self):
        import gc,weakref
        step=self.case()
        pair=step.produce(self.x,self.raw,self.spans,self.edges,1)
        self.read(step,'A',pair,4)
        self.read(step,'B',pair,2)
        view=pair[0][1:2]
        original=weakref.ref(pair[1].untyped_storage())
        del pair
        gc.collect()
        self.assertIsNone(original())
        self.assertFalse(step.pending)
        step.outside(view.clone(),None)
        with self.assertRaisesRegex(ValueError,'UNDECLARED_READER'):
            step.outside(view,None)

    def test_nonproducer_and_duplicate_weight(self):
        for mode in ('transfer','weight_scale','weight','previous'):
            with self.assertRaisesRegex(ValueError,'NOT_PRODUCER'):
                self.case(mode)
        self.a.weight=self.b.weight
        with self.assertRaisesRegex(ValueError,'DUPLICATE_STORE'):
            self.case()


class BoundRoutes(unittest.TestCase):
    def setup_route(self,fused=False):
        from test_projection_manifest import model_fixture
        from fault_injection.b3.service_projection_binding import BoundInventory
        from fault_injection.b3.service_projection_dispatch import selection, BoundDispatch
        runner,identity,digest,config=model_fixture('q4',fused)
        cache=BoundInventory(runner,identity,'epoch',digest,config)
        args=(cache,runner,identity,'epoch','b3.row9.quant_saturation')
        chosen=selection(*args,layers=[3,7],module_glob='*.self_attn.*')
        self.args=args
        self.options=dict(layers=[3,7],module_glob='*.self_attn.*')
        return BoundDispatch(*args,chosen.ticket,**self.options)

    def test_scope_requires_all_owners_even_before_shared_path_is_taken(self):
        from fault_injection.b3.service_projection_dispatch import selection,BoundDispatch
        d=self.setup_route()
        with self.assertRaisesRegex(ValueError,'GROUPED_ADAPTER_REQUIRED'):
            selection(*self.args)
        with self.assertRaisesRegex(ValueError,'SHARED_CLOSURE'):
            selection(*self.args,module_glob='*.self_attn.qkv_proj')
        with self.assertRaisesRegex(ValueError,'SCOPE_DRIFT'):
            BoundDispatch(*self.args,d.scope.ticket,layers=[3],module_glob='*.self_attn.*')
        other=self.setup_route()
        with self.assertRaisesRegex(ValueError,'SCOPE_DRIFT'):
            BoundDispatch(*self.args,d.scope.ticket,**self.options)
        self.assertNotEqual(other.scope.ticket,d.scope.ticket)

    def test_fused_separate_and_repeated_batches(self):
        for fused in (False,True):
            d=self.setup_route(fused)
            self.assertEqual(len(d.modules),2 if fused else 4)
            self.assertEqual(sum(len(slices) for _,slices in d.scope.physical),4)
            for size in (1,255,256,257):
                d.begin()
                spans=(Span('example',0,size),)
                x=torch.ones((size,2))
                for path,module in sorted(d.modules.items(),reverse=True):
                    if not fused and size<=256:
                        if path not in d.shared:
                            continue
                        readers=[module,d.modules[d.shared[path]]]
                        pair=d.produce(module,x,dq(x),spans,0,prepared=True,prefix=size)
                    else:
                        readers=[module]
                        pair=d.produce(module,x,dq(x),spans,0)
                    for obj in readers:
                        d.consume(obj,0,qmm,pair[0],obj.weight,obj.weight_scale,
                                  pertoken_scale=pair[1])
                self.assertFalse(d.end()['not_triggered'])
            info=d.report()
            self.assertEqual(info['events']['steps'],4)
            self.assertEqual(info['routes'],dict(local=8) if fused else dict(local=4,shared=6))
            self.assertTrue(all(n==4 for n in info['physical_reads'].values()))
            self.assertFalse(info['open_step'] or info['unobserved'])

    def test_aborting_a_step_never_counts_a_dispatch_twice(self):
        d=self.setup_route()
        d.begin()
        d.end()
        self.assertEqual(d.report()['events'],{'steps':1})
        d.begin()
        x=torch.ones((2,2))
        m=next(iter(d.modules.values()))
        d.produce(m,x,dq(x),[Span('a',0,2)],0)
        with self.assertRaisesRegex(ValueError,'UNCONSUMED'):
            d.end()
        d.abort(RuntimeError('already failed'))
        self.assertEqual(d.report()['events']['failed'],1)
        self.assertEqual(d.report()['first_failure'],'PROJECTION_EVENT_UNCONSUMED')
        self.assertFalse(d.report()['open_step'])
        other=self.setup_route()
        self.args[0].invalidate()
        with self.assertRaisesRegex(ValueError,'GENERATION'):
            other.begin()
