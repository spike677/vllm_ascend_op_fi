"""Exercise actual operand routes with daily statistics and unchanged execution."""
import types,unittest
import torch
from fault_injection.b3.effect_changes import EffectChanges

def recording(r):
    r.effect_changes=EffectChanges();r.sequence=7;r.request_ids=['request'];return r

class DailyEffectRoutes(unittest.TestCase):
    def changed(self,r,site,component):
        rows=[x for x in r.effect_changes.report(site) if x['component']==component]
        self.assertEqual(len(rows),1);self.assertGreater(rows[0]['changed_elements'],0)
        self.assertEqual(rows[0]['calls'],1);self.assertEqual(rows[0]['sample_request_ids'],['request'])
        return rows[0]

    def test_kv_writer_records_only_actual_operand_then_consumer_and_restoration(self):
        from fault_injection.b3.runtime import Runtime
        from fault_injection.b3.storage import SlotLedger
        from fault_injection.b3.primitives import key_quant
        from test_kv_slot_contract import notice
        import test_kv_backend_observer as fixture
        for fail in (False,True):
            backend,observer,args=fixture.KVBackendObserverTests().fixture()
            backend.reshape_and_cache=backend.writer;backend.do_kv_cache_update=backend.writer;backend.forward_impl=backend.reader
            r=recording(Runtime.__new__(Runtime));r.owner='owner';r.request_ids=['actual']
            r.recipe=dict(kind='kv',handler='key_quant',granularity='head',format='floating',scale_source='post')
            r.targets=['layer.3'];r.indices={'layer.3':0};r.counts=torch.zeros(1,3,dtype=torch.int64)
            r.kv_notices={'actual':notice()};r.kv_ledger=SlotLedger(1000000);r.call_ordinals=[0]
            r.acceptance_trace=None;r.kv_dispatchers=[];r.failure=None
            r.target_cache={'b3.row14.key_integer_quant.token_post':[('layer.3',types.SimpleNamespace(impl=backend))]}
            r._pin=lambda obj,name,fn,**kw:setattr(obj,name,fn)
            r._install_kv_dispatchers();before=backend.key_cache.clone();saved=args[1].clone();backend.raises=fail
            if fail:
                with self.assertRaisesRegex(RuntimeError,'actual writer failed'):backend.reshape_and_cache(*args)
                self.assertEqual(r.effect_changes.report('layer.3'),[])
                self.assertTrue(torch.equal(backend.key_cache,before));continue
            result=backend.reshape_and_cache(*args)
            expected,valid=key_quant(args[1],granularity='head',format='floating')
            self.assertIs(result[1],args[1]);self.assertTrue(torch.equal(args[1],saved))
            actual=backend.key_cache.view(-1,2,8).index_select(0,args[4].slot_mapping)
            self.assertTrue(torch.equal(actual,expected));self.assertTrue(bool(valid))
            self.assertTrue(torch.equal(backend.reader(*args),expected.sum(dim=-1)))
            r.kv_ledger.consumed('layer.3','actual');proofs=r.kv_ledger.release(notice())
            self.assertTrue(torch.equal(backend.key_cache,before));self.assertEqual(r.kv_ledger.bytes,0)
            self.assertEqual(proofs[0]['before_sha256'],proofs[0]['restored_sha256'])
            effects=r.effect_changes.report('layer.3');self.assertEqual(len(effects),1)
            self.assertEqual(effects[0]['component'],'key_writer_operand');self.assertEqual(effects[0]['calls'],1)
            self.assertEqual(effects[0]['changed_elements'],int((saved!=expected).sum()))
            self.assertGreater(effects[0]['changed_elements'],0)

    def test_native_writer_proves_actual_padded_value_slot(self):
        from fault_injection.b3.runtime import Runtime
        raw = torch.zeros(2 * 576, dtype=torch.bfloat16)
        value_cache = raw.as_strided((2, 2, 2, 64), (576, 128, 64, 1), 256)
        calls = []
        def writer(query, key, value, slot_mapping):
            calls.append(1)
            value_cache[1, 1].copy_(value[0]); return query, key, value
        backend = types.SimpleNamespace(value_cache=value_cache,
            reshape_and_cache=writer, do_kv_cache_update=writer, forward_impl=lambda: None)
        r = Runtime.__new__(Runtime); r.owner = 'owner'; r.recipe = {'kind': 'native_kv'}
        r.request_ids = ['actual']; r.targets = ['layer.3']; r.indices = {'layer.3': 0}
        r.kv_notices = {'actual': dict(full_attention_layers=['layer.3'], token_count=1,
            allocation_block_size=2, pages=[(0, 0), (0, 1)], group_id=0, token_start=3)}
        r.native_kv_writes = {}; r.kv_dispatchers = []
        r.target_cache = {'b3.row14.key_integer_quant.token_post': [('layer.3', types.SimpleNamespace(impl=backend))]}
        r._pin = lambda obj, name, fn, **kw: setattr(obj, name, fn)
        r._install_kv_dispatchers()
        value = torch.ones((1, 2, 64), dtype=torch.bfloat16)
        query = torch.zeros_like(value); slots = torch.tensor([3])
        result = backend.reshape_and_cache(query, query, value, slots)
        self.assertIs(result[2], value); self.assertEqual(len(calls), 1)
        self.assertEqual(r.native_kv_writes['layer.3']['slot'], 3)
        self.assertTrue(bool(r.native_kv_writes['layer.3']['valid']))
        self.assertTrue(torch.equal(value_cache[1, 1], value[0]))

    def test_alias_uses_completed_single_writer_vs_actual_stale_base(self):
        from test_alias import AliasTests
        from fault_injection.b3.runtime import Consumption
        r,m=AliasTests().make();r.acceptance_trace=None;recording(r)
        with Consumption(r):out=m()*2
        self.assertTrue(torch.equal(out,torch.full((2,4),6,dtype=torch.bfloat16)))
        self.assertEqual(m.impl.calls,1);self.assertEqual(r.counts.tolist(),[[1,1,0]])
        self.assertEqual(self.changed(r,'s','completed_writer_vs_stale_base')['changed_elements'],8)
        r.owner=None;self.assertTrue(torch.equal(m(),torch.full((2,4),99,dtype=torch.bfloat16)))

    def test_sampling_records_private_noise_and_preserves_rng(self):
        from fault_injection.b3.sampling import NoiseMode
        r=recording(types.SimpleNamespace(failure=None,targets=['sampling'],counts=torch.zeros(1,3,dtype=torch.int64)))
        rng=torch.get_rng_state().clone();q=torch.arange(1,9,dtype=torch.float32).reshape(1,8);saved=q.clone()
        probs=torch.ones_like(q);expected=probs/q;expected[:,1::2]/=65536
        with NoiseMode(r,probs) as mode:out=probs.div_(q)
        self.assertTrue(torch.equal(out,expected));self.assertTrue(torch.equal(q,saved))
        self.assertTrue(torch.equal(torch.get_rng_state(),rng));self.assertEqual(mode.calls,1)
        self.assertEqual(self.changed(r,'sampling','noise_operand')['changed_elements'],4)

    def test_rope_records_actual_private_lookup_not_position_count(self):
        from test_rope import RopeTests,fused,CALLS
        from fault_injection.b3.rope import RopeMode
        r,m=RopeTests().make('position_row_swap');recording(r)
        positions=torch.tensor([[1,3]]*3);cos=m.rotary_emb.cos_sin_cache[positions];saved=cos.clone();CALLS.clear()
        with RopeMode(r,'s',m,positions):fused(torch.ones((2,1,4),dtype=torch.bfloat16),cos)
        self.assertEqual(len(CALLS),1);self.assertTrue(torch.equal(cos,saved))
        self.assertTrue(torch.equal(CALLS[0],m.rotary_emb.cos_sin_cache[(positions+4095)%8192]))
        self.changed(r,'s','cos_sin_operand')

    def test_native_input_records_actual_write_before_standard_restore(self):
        from test_native import runtime
        from test_quant import dynamic_quant,qmm
        from fault_injection.b3.quant import QuantMode
        r=recording(runtime());r.indices={'layer.q':0};r.recipe={'handler':'input_buffer_swap'};r.pending={}
        x=torch.ones((2,8),dtype=torch.bfloat16);saved=x.clone();source=torch.arange(1,17).reshape(2,8).to(torch.bfloat16)
        r.native_residuals={'layer':source};w=torch.ones((8,3),dtype=torch.int8);scale=torch.ones(3)
        eq,es=dynamic_quant(source);expected=qmm(eq,w,scale,es)
        with QuantMode(r,'layer.q',x):q,s=dynamic_quant(x);out=qmm(q,w,scale,s)
        self.assertTrue(torch.equal(out,expected));self.assertTrue(torch.equal(x,saved));self.assertEqual(r.native.count(),0)
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        self.assertEqual(self.changed(r,'layer.q','native_input_region')['changed_elements'],15)

    def test_collective_records_send_operand_before_inplace_consumer(self):
        from test_communication import CommunicationTests
        from fault_injection.b3.communication import reduce
        r=recording(CommunicationTests().make());x=torch.tensor([-4.,-2.,-1.,0.,1.,2.,4.],dtype=torch.bfloat16);saved=x.clone();seen=[]
        def consume(value):seen.append(value.clone());value.mul_(2);return value
        out=reduce(r,x,consume);expected=torch.tensor([-4.,0.,0.,0.,0.,0.,4.],dtype=torch.bfloat16)
        self.assertEqual(len(seen),1);self.assertTrue(torch.equal(out,expected*2));self.assertTrue(torch.equal(x,saved))
        self.assertEqual(self.changed(r,'@tp','send_buffer')['changed_elements'],4)
        r=recording(CommunicationTests().make());reduce(r,torch.zeros(4,dtype=torch.bfloat16),lambda x:x)
        self.assertEqual(r.effect_changes.report('@tp')[0]['changed_elements'],0)

    def test_visual_records_actual_operand_values_across_cast_without_replay(self):
        from fault_injection.b3.vision import VisionMode
        from fault_injection.b3.runtime import Consumption
        from fault_injection.b3.primitives import mantissa
        m=torch.nn.Conv3d(2,3,(2,16,16),stride=(2,16,16),dtype=torch.bfloat16).eval();m.requires_grad_(False)
        x=torch.linspace(-2,2,2048).reshape(2,2,2,16,16).to(torch.bfloat16);saved=x.clone();weight=m.weight.clone();bias=m.bias.clone()
        r=recording(types.SimpleNamespace(recipe={'handler':'compute_precision'},indices={'s':0},counts=torch.zeros(1,3,dtype=torch.int64),pending={},failure=None,weight_pointers={},kv_pointers={}))
        with Consumption(r),VisionMode(r,'s',m) as mode:out=m(x);out.add(1)
        expected=torch.nn.functional.conv3d(mantissa(x.half(),0),mantissa(weight.half(),0),mantissa(bias.half(),0),stride=(2,16,16)).to(x.dtype)
        self.assertTrue(torch.equal(out,expected));self.assertEqual(mode.calls,1);self.assertEqual(r.counts.tolist(),[[1,1,0]])
        self.assertTrue(torch.equal(x,saved));self.assertTrue(torch.equal(m.weight,weight));self.assertTrue(torch.equal(m.bias,bias))
        self.changed(r,'s','input_operand_values');self.changed(r,'s','weight_operand_values')

if __name__=='__main__':unittest.main()
