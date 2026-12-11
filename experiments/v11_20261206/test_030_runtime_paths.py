import types,unittest
import torch
from fault_injection.b3.row26 import ResidualMode
from fault_injection.b3.native import validate_residual_sources
from fault_injection.b3.attention import validate as validate_attention
from fault_injection.b3.rope import RopeMode
from fault_injection.b3.unreviewed_path import UnreviewedPath
from test_row26 import context,proof
import test_rope as rope_fixture
fused,CALLS=rope_fixture.fused,rope_fixture.CALLS

@torch.library.custom_op('m4_norm::npu_add_rms_norm_bias',mutates_args=())
def add_bias(x1:torch.Tensor,x2:torch.Tensor,gamma:torch.Tensor,beta:torch.Tensor|None=None,epsilon:float=1e-6)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    x=x1+x2;rstd=torch.rsqrt(x.float().pow(2).mean(-1,keepdim=True)+epsilon)
    y=(x.float()*rstd*gamma.float()).to(x.dtype)
    if beta is not None:y=y+beta
    return y,rstd,x

class Runtime030Tests(unittest.TestCase):
    def test_new_norm_schema_consumes_full_residual_and_restores_without_alias(self):
        r=context();source=torch.full((2,3072),3,dtype=torch.bfloat16)
        residual=torch.full((2,5120),9,dtype=torch.bfloat16);saved=residual.clone()
        schema=add_bias._opoverload._schema
        self.assertTrue(all(a.alias_info is None for a in schema.arguments));self.assertTrue(all(a.alias_info is None for a in schema.returns))
        mode=ResidualMode(r,'layer.self_attn.attn',proof(r,source),residual)
        with mode:y,rstd,summed=add_bias(torch.ones_like(residual),residual,torch.ones(5120,dtype=torch.bfloat16))
        self.assertTrue(torch.equal(summed[:,:3072],source+1));self.assertTrue(torch.equal(summed[:,3072:],saved[:,3072:]+1))
        self.assertTrue(torch.equal(residual.view(torch.uint8),saved.view(torch.uint8)))
        self.assertFalse(any(t.untyped_storage().data_ptr()==residual.untyped_storage().data_ptr() for t in (y,rstd,summed)))
        self.assertEqual(r.counts.tolist(),[[1,1,0]]);self.assertEqual(mode.calls,1);self.assertEqual(r.native.count(),0)

    def test_one_dimensional_mrope_matches_the_real_three_plane_lookup(self):
        for handler in ('position_clip','position_row_swap'):
            r,m=rope_fixture.RopeTests().make(handler);m.config=types.SimpleNamespace(model_type='qwen3_5')
            m.rotary_emb.mrope_section=[1,1,0]
            p=torch.tensor([4096,7000]);cos=m.rotary_emb.cos_sin_cache[p.expand(3,-1)];saved=cos.clone()
            CALLS.clear()
            with RopeMode(r,'s',m,p):fused(torch.ones((2,1,4),dtype=torch.bfloat16),cos)
            donor=p.clamp_max(4095) if handler=='position_clip' else (p+4095)%8192
            self.assertEqual(len(CALLS),1);self.assertTrue(torch.equal(CALLS[0],m.rotary_emb.cos_sin_cache[donor.expand(3,-1)]))
            self.assertTrue(torch.equal(cos,saved));self.assertEqual(r.counts.tolist(),[[1,1,0]])
        r,m=rope_fixture.RopeTests().make('position_clip');p=torch.tensor([4096]);cos=m.rotary_emb.cos_sin_cache[p.expand(3,-1)]
        with RopeMode(r,'s',m,p):fused(torch.ones((1,1,4),dtype=torch.bfloat16),cos)
        self.assertEqual(r.failure,'B3_ROPE_POSITIONS_LAYOUT');self.assertEqual(r.counts.tolist(),[[0,0,1]])

    def test_pcp_and_sequence_parallel_unproven_joins_remain_unknown(self):
        r=types.SimpleNamespace(model_device=torch.device('cpu'))
        impl=type('AscendAttentionBackendImpl',(),{})();impl.pcp_enabled=True
        with self.assertRaisesRegex(UnreviewedPath,'PCP_GATHERED'):validate_attention(r,impl)
        impl.pcp_enabled=False;impl.vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(prefill_context_parallel_size=2))
        with self.assertRaises(UnreviewedPath):validate_attention(r,impl)
        impl.vllm_config.parallel_config.prefill_context_parallel_size=1;validate_attention(r,impl)
        r.modules={'layer':types.SimpleNamespace(input_layernorm=object(),post_attention_layernorm=object(),use_attn_reduce_scatter_for_moe=True)}
        with self.assertRaisesRegex(UnreviewedPath,'SEQUENCE_PARALLEL'):validate_residual_sources(r)
        r.modules['layer'].use_attn_reduce_scatter_for_moe=False;validate_residual_sources(r)

    def test_unreviewed_branch_is_unknown_not_an_incompatible_environment(self):
        from fault_injection.b3.environment_runtime import evaluate
        r=types.SimpleNamespace(model_device=types.SimpleNamespace(type='npu'),
            startup_identity_probe=dict(status='PASS',evidence={'verified_identity':True}),
            stack_adapter=types.SimpleNamespace(recipe_observations={}),environment_identity={'image':'test'},boot_id='boot')
        result=evaluate(r,'case',[],dict(supported=False,unreviewed_path=True,reason='M4_PCP_GATHERED_REQUEST_PAGE_OWNERSHIP_UNPROVEN'))
        self.assertEqual(result['state'],'unknown');self.assertFalse(result['allowed'])

if __name__=='__main__':unittest.main()
