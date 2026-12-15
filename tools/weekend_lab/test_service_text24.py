"""Exercise real role bindings on a CPU-only scheduled Q/K path."""
import unittest
from dataclasses import replace
from types import SimpleNamespace as Obj
from unittest.mock import patch

import torch
from torch import nn

from fault_injection.b3.service_catalogue import NORM, ROTARY, TEXT_MODES, TEXT_CONTRACTS
from fault_injection.b3.service_text import Q4Text, OWNER, q4_heads, text_candidate
from fault_injection.b3.service_worker import Binding, RECIPES, CONTRACTS
from test_squeeze_v2_19 import Runner


class AscendGemmaRMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('weight', torch.full((256,), .25, dtype=torch.bfloat16))
        self.variance_epsilon = 1e-6

    def forward(self, x, residual=None):
        return (x.float()*torch.rsqrt(x.float().square().mean(-1, keepdim=True)
                +self.variance_epsilon)*(1+self.weight.float())).to(x.dtype)


class _Qwen4ExpPreparedRotaryEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('cos_sin_cache', torch.arange(4120).remainder(17).view(-1,1)
                             .repeat(1,64).to(torch.bfloat16))
        self.calls = 0

    def forward(self, positions, query, key):
        return self._forward_prepared(positions,query,key)

    def _forward_prepared(self, positions, query, key):
        self.calls += 1
        self.seen = self._prepared_cos_sin
        if self.raise_on_read:
            raise RuntimeError('reader_error')
        return (query+self.seen[:,0:1],key+self.seen[:,0:1])


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_norm=AscendGemmaRMSNorm()
        self.rotary_emb=_Qwen4ExpPreparedRotaryEmbedding()
        self.rotary_emb.raise_on_read=False
        self.num_heads,self.num_kv_heads,self.head_dim=2,1,256
        self.fused=False

    def _main_fused_norm_rope_eligible(self, x, p):
        return self.fused


class TextRunner(Runner):
    __module__='vllm_ascend.worker.v2.model_runner'

    def __init__(self):
        super().__init__()
        self.model=nn.Module()
        parent=self.model
        for name in OWNER.split('.')[:-1]:
            child=nn.Module()
            parent.add_module(name,child)
            parent=child
        self.owner=Attention()
        parent.add_module(OWNER.split('.')[-1],self.owner)
        self.vllm_config=Obj(model_config=Obj(
            hf_config=Obj(model_type='qwen4_moe',architectures=['Qwen4MoeForConditionalGeneration']),
            hf_text_config=Obj(model_type='qwen4_moe_text',num_attention_heads=4,num_key_value_heads=2,head_dim=256)),
            parallel_config=Obj(tensor_parallel_size=2))

    def execute_model(self,scheduler,case='normal'):
        self.prepare_inputs(scheduler)
        a=self.owner
        pos=torch.tensor([4095,4096,4097,3,4,0])
        rot=a.rotary_emb
        self.original=rot._prepared_cos_sin=rot.cos_sin_cache[pos]
        self.before=self.original.clone()
        x=torch.ones(6,2,256,dtype=torch.bfloat16)
        k=torch.full((6,256),.5,dtype=x.dtype)
        if a._main_fused_norm_rope_eligible(x,pos):
            return x.flatten(1),k
        out=a.q_norm(x,None) if case=='refusal' else a.q_norm(x)
        if case=='no-reader':
            return out.flatten(1),k
        if case=='copy':
            out=out.clone()
        return rot(pos,out.flatten(1),k)


class TextRoleTest(unittest.TestCase):
    def setUp(self):
        self.r=TextRunner()
        self.p=Obj(num_scheduled_tokens={'first':3,'second':2})
        self.a=self.r.owner
        self.rot=self.a.rotary_emb

    def live(self,mode,**kw):
        spec=replace(TEXT_MODES[mode],**kw)
        target=self.rot if spec.role==ROTARY else self.a.q_norm
        live=Q4Text(self.r,target,None,spec,measure=True)
        live.attach()
        self.addCleanup(live.detach)
        return live

    def test_both_sequences_pad_and_restore(self):
        base=self.r.execute_model(self.p)
        live=self.live('norm_output',gain=4)
        for _ in range(2):
            q,k=self.r.execute_model(self.p)
            self.assertTrue((q[:-1]!=base[0][:-1]).all())
            self.assertTrue(torch.equal(q[-1],base[0][-1]))
            self.assertTrue(torch.equal(k,base[1]))
        report=live.report()
        self.assertEqual((report['readers'],report['padding'],report['attempts']['hits']),(4,2,2))
        self.assertEqual(report['missing'],0)
        live.detach()
        self.assertTrue(torch.equal(self.r.execute_model(self.p)[0],base[0]))
        self.assertNotIn('forward',vars(self.rot))

    def test_clip_and_previous_are_separate(self):
        for mode,indices in [('position_clip',[4095,4095,4095,3,4,0]),
                             ('previous_position',[4094,4095,4096,2,3,0])]:
            live=self.live(mode)
            self.r.execute_model(self.p)
            self.assertTrue(torch.equal(self.rot.seen,self.rot.cos_sin_cache[indices]))
            self.assertIs(self.rot._prepared_cos_sin,self.r.original)
            self.assertTrue(torch.equal(self.r.before,self.r.original))
            self.assertEqual(live.report()['attempts']['hits'],1)
            live.detach()

    def test_no_replay_when_real_reader_raises(self):
        live=self.live('position_clip')
        self.rot.raise_on_read=True
        with self.assertRaisesRegex(RuntimeError,'reader_error'):
            self.r.execute_model(self.p)
        self.assertEqual(self.rot.calls,1)
        self.assertIs(self.rot._prepared_cos_sin,self.r.original)
        self.assertEqual(live.report()['attempts']['hits'],0)

    def test_refusal_and_missing_reader_count_once(self):
        live=self.live('variance_under')
        for i,case in enumerate(('refusal','no-reader','copy'),1):
            self.r.execute_model(self.p,case)
            row=live.report()
            self.assertEqual(row['rejected']+row['attempts']['failed'],i)
            self.assertEqual(row['attempts']['hits'],0)
        self.r.execute_model(self.p)
        self.assertEqual(live.report()['attempts']['hits'],1)

    def test_fused_no_write_no_route_override(self):
        self.a.fused=True
        base=self.r.execute_model(self.p)
        live=self.live('norm_output')
        self.assertTrue(torch.equal(self.r.execute_model(self.p)[0],base[0]))
        self.assertEqual(live.report()['fused_steps'],1)
        self.assertEqual(live.report()['attempts']['hits'],0)
        self.assertEqual(self.rot.calls,0)
        self.assertTrue(self.a.fused)

    def test_per_role_discovery_isolation_and_capacity(self):
        from fault_injection.b3.service_worker import resolve_sites, deployment, PROFILES
        c=self.r.vllm_config
        c.cache_config=Obj(enable_prefix_caching=True)
        c.model_config.enforce_eager=True
        c.parallel_config.enable_expert_parallel=False
        c.parallel_config.data_parallel_size=c.parallel_config.pipeline_parallel_size=1
        c.lora_config=c.speculative_config=c.kv_transfer_config=None
        c.scheduler_config=Obj(max_num_seqs=8,async_scheduling=True,max_num_batched_tokens=2048)
        for limit in (2048,4096,8192):
            c.model_config.max_model_len=limit
            identity=dict(rank=0,tp=[0,1],ep=None,boot='abc',profile='q4-tp2',runtime=deployment(self.r),
                          versions={},software={'sha256':'cpu'},plugin=True,measure=False,hardware='cpu')
            with patch('fault_injection.b3.service_worker.projection_candidate',
                       side_effect=ValueError('NO_QUANT')),patch(
                       'fault_injection.b3.service_text.dispatch',return_value={'parent_fused':False}),patch.dict(
                       'os.environ',{'DCAT_SERVICE_TRIAL_FILE':''}):
                sites=resolve_sites(self.r,PROFILES['q4-tp2'],list(RECIPES),identity,{'0':'abc','1':'def'})
            self.assertIn('NO_QUANT',sites['b3.row9.quant_saturation']['reason'])
            for name,contract in TEXT_CONTRACTS.items():
                entry=sites[name]
                self.assertEqual(entry['role'],contract.role.key)
                self.assertNotIn('permit',entry)
                expected=('TRIGGER_OUTSIDE_CAPACITY' if contract.mode=='position_clip' and limit<=4096
                          else 'SERVICE_READ_ONLY')
                self.assertIn(expected,entry['reason'])

    def test_read_only_selection_without_projection(self):
        identity=dict(rank=1,tp=[0,1],ep=None,boot='boot',profile='test',runtime={},versions={},
                      software={'sha256':'s'},plugin=True,measure=False,hardware='cpu')
        with patch('fault_injection.b3.service_text.dispatch',return_value={'parent_fused':False}):
            site,module,adapter=text_candidate(self.r,identity,NORM)
            self.assertIs(module,self.a.q_norm)
            self.assertIs(adapter,Q4Text)
            self.assertEqual(site['ownership']['q'],[2,4])
            del self.a.q_norm
            self.assertIs(text_candidate(self.r,identity,ROTARY)[1],self.rot)
            self.a.other=self.rot
            with self.assertRaisesRegex(ValueError,'AMBIGUOUS'):
                text_candidate(self.r,identity,ROTARY)
        self.a.num_heads=8
        with self.assertRaisesRegex(ValueError,'HEAD_LAYOUT'):
            q4_heads(self.r,self.a,identity)

    def test_binding_cleanup_without_qmm_parameters(self):
        name='b3.row30.norm_variance_over'
        action=dict(service='svc',owner='a',generation=1,action='enable')
        self.assertIs(RECIPES[name],CONTRACTS[name])
        bind=Binding(self.r,self.a.q_norm,Q4Text,None,role=NORM)
        bind.step('drained',action,name)
        bind.step('applied',action,name)
        self.r.execute_model(self.p)
        action['action']='disable'
        bind.step('drained',action,name)
        output=bind.step('applied',action,name)
        self.assertTrue(output['idle_audit'] and output['bytes_verified'])
        self.assertEqual(output['final']['attempts']['hits'],1)
        self.assertTrue(bind.snapshot()['idle'])

    def test_reader_and_explicit_scope_for_service(self):
        from dcatpfi_tools.service_control import recipe
        q4=dict(runtime=dict(model_role='qkv'))
        v41=dict(runtime=dict(model_role='index_query'))
        for name,spec in TEXT_CONTRACTS.items():
            self.assertIs(RECIPES[name],spec)
            self.assertIsNone(recipe(name)['consumer'])
            self.assertEqual(recipe(name,q4)['consumer'],spec.role.reader('q4'))
            self.assertEqual(recipe(name,v41)['consumer'],spec.role.reader('v41'))
        p=recipe('b3.row20.input_buffer_swap',q4,OWNER+'.qkv_proj')
        self.assertEqual(p['scope'],OWNER+'.qkv_proj')
        self.assertNotEqual(p['scope'],p['legacy_scope'])
