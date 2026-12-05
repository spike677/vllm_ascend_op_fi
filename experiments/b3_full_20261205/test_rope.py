import types
import unittest
import torch
from fault_injection.b3.rope import RopeMode
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from fault_injection.b3.recipes import SemanticTargets
from fault_injection.b3.rope import install

CALLS=[]


@torch.library.custom_op('b3_fulltest::triton_split_qkv_rmsnorm_mrope',mutates_args=())
def fused(qkv:torch.Tensor,cos_sin:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    CALLS.append(cos_sin.clone())
    cos,sin=cos_sin[0].unsqueeze(1).chunk(2,-1)
    x,y=qkv.chunk(2,-1)
    key=torch.cat((x*cos-y*sin,y*cos+x*sin),-1)
    return key.clone(),key


class RopeTests(unittest.TestCase):
    def test_shared_rotary_cache_preserves_each_fused_parent_and_counts_once(self):
        class Rotary(torch.nn.Module):
            def __init__(self):
                super().__init__()
                angle=torch.arange(8192).float().unsqueeze(-1)/10
                self.cos_sin_cache=torch.cat((torch.cos(angle).expand(-1,2),torch.sin(angle).expand(-1,2)),-1).to(torch.bfloat16)
        class Attention(torch.nn.Module):
            def __init__(self,rotary):super().__init__();self.rotary_emb=rotary
            def forward(self,positions):
                return fused(torch.ones((1,1,4),dtype=torch.bfloat16),self.rotary_emb.cos_sin_cache[positions])
        for handler in ('position_clip','position_row_swap'):
            model=torch.nn.Module();model.layers=torch.nn.ModuleList()
            shared=Rotary()
            for _ in range(4):
                layer=torch.nn.Module();layer.self_attn=Attention(shared);model.layers.append(layer)
            modules=dict(model.named_modules());resolver=SemanticTargets(model,modules)
            pairs=resolver.resolve('attention.rope')
            self.assertEqual([name for name,_ in pairs],[f'layers.{i}.self_attn.rotary_emb' for i in range(4)])
            self.assertEqual(len({id(m) for _,m in pairs}),1)
            self.assertNotIn(pairs[1][0],modules)  # named_modules deduplicates the cache.
            from fault_injection.b3.runtime import Runtime
            metadata=Runtime._describe(types.SimpleNamespace(rank=0,modules=modules,_source_sha=lambda path:'a'*64),
                'b3.row6.position_clip' if handler=='position_clip' else 'b3.row22.position_row_swap',pairs)
            self.assertEqual([t['fused_parent']['name'] for t in metadata['targets']],
                [f'layers.{i}.self_attn' for i in range(4)])
            self.assertEqual({t['rotary_cache']['canonical_module'] for t in metadata['targets']},
                {'layers.0.self_attn.rotary_emb'})
            r=types.SimpleNamespace(target_cache={'case':pairs},catalogue={'case':{'recipe':{'kind':'rope'}}},
                modules=modules,owner='o',recipe={'kind':'rope','handler':handler},
                indices={name:i for i,(name,_) in enumerate(pairs)},counts=torch.zeros(4,3,dtype=torch.int64),
                pre_rope={},failure=None,sequence=1,request_ids=['r'])
            r._pin=lambda obj,name,fn,**kw:setattr(obj,name,fn)
            r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
            saved=shared.cos_sin_cache.clone();install(r);CALLS.clear()
            for layer in model.layers:layer.self_attn(torch.tensor([[7000]]*3))
            self.assertEqual(len(CALLS),4)
            self.assertEqual(r.counts.tolist(),[[1,1,0]]*4)
            self.assertEqual({e['site'] for e in r.acceptance_trace.events},{name+'/cos_sin' for name,_ in pairs})
            self.assertTrue(r.acceptance_trace.summary()['complete']);self.assertIsNone(r.failure)
            self.assertTrue(torch.equal(shared.cos_sin_cache,saved))
            r.owner=None
            for layer in model.layers:layer.self_attn(torch.tensor([[7000]]*3))
            self.assertEqual(len(CALLS),8);self.assertEqual(r.counts.tolist(),[[1,1,0]]*4)

    def test_acceptance_actual_fused_reader_and_below_threshold_skip(self):
        for position in (42,4096):
            r,m=self.make('position_clip');r.sequence=1;r.request_ids=['r']
            r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
            positions=torch.tensor([[position]]*3);cos=m.rotary_emb.cos_sin_cache[positions]
            CALLS.clear()
            with RopeMode(r,'s',m,positions):fused(torch.ones((1,1,4),dtype=torch.bfloat16),cos)
            self.assertEqual(len(CALLS),1)
            self.assertTrue(r.acceptance_trace.summary()['complete'])
            self.assertEqual(r.acceptance_trace.summary()['counts']['applied'],int(position>=4096))
            if position>=4096:self.assertEqual(r.acceptance_trace.events[0]['readers'],['b3_fulltest::triton_split_qkv_rmsnorm_mrope'])
    def make(self,handler):
        angle=torch.arange(8192).float().unsqueeze(-1)/10
        cache=torch.cat((torch.cos(angle).expand(-1,2),torch.sin(angle).expand(-1,2)),-1).to(torch.bfloat16)
        module=types.SimpleNamespace(rotary_emb=types.SimpleNamespace(cos_sin_cache=cache))
        runtime=types.SimpleNamespace(indices={'s':0},counts=torch.zeros(1,3,dtype=torch.int64),
            recipe={'handler':handler},failure=None,pre_rope={})
        return runtime,module

    def test_clip_real_threshold_and_private_donor_one_call(self):
        r,m=self.make('position_clip');qkv=torch.ones((2,1,4),dtype=torch.bfloat16)
        for positions,expected_calls in ((torch.tensor([[1,4095]]*3),0),(torch.tensor([[4096,7000]]*3),1)):
            cos=m.rotary_emb.cos_sin_cache[positions];saved=cos.clone();CALLS.clear()
            with RopeMode(r,'s',m,positions):result=fused(qkv,cos)
            self.assertEqual(len(CALLS),1)
            self.assertTrue(torch.equal(CALLS[0],m.rotary_emb.cos_sin_cache[positions.clamp_max(4095)]))
            self.assertTrue(torch.equal(cos,saved))
            self.assertEqual(int(r.counts[0,0]),expected_calls)

    def test_row_swap_exact_cache_and_unproven_lookup_no_mutation(self):
        r,m=self.make('position_row_swap');positions=torch.tensor([[1,3]]*3)
        qkv=torch.ones((2,1,4),dtype=torch.bfloat16);cos=m.rotary_emb.cos_sin_cache[positions]
        with RopeMode(r,'s',m,positions):fused(qkv,cos)
        self.assertTrue(torch.equal(CALLS[-1],m.rotary_emb.cos_sin_cache[(positions+4095)%8192]))
        bad=cos+1
        with RopeMode(r,'s',m,positions):fused(qkv,bad)
        self.assertTrue(torch.equal(CALLS[-1],bad))
        self.assertEqual(r.counts.tolist(),[[1,1,1]])

    def test_pre_rope_is_private_derived_control_joined_to_actual_key(self):
        r,m=self.make('key_quant');positions=torch.tensor([[1,3]]*3)
        qkv=torch.arange(8).reshape(2,1,4).to(torch.bfloat16);cos=m.rotary_emb.cos_sin_cache[positions]
        CALLS.clear()
        with RopeMode(r,'s',m,positions,pre=True):actual=fused(qkv,cos)
        key,pre=r.pre_rope['s']
        self.assertEqual(len(CALLS),2)
        self.assertIs(key,actual[1])
        self.assertTrue(torch.equal(pre,qkv))
        self.assertFalse(torch.equal(key,pre))
