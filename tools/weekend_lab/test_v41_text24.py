from types import SimpleNamespace as Obj
import unittest

import torch
from torch import nn
from fault_injection.b3.service_catalogue import TEXT_MODES
from fault_injection.b3.service_v41_text import V41Norm
from test_squeeze_v1_19 import Runner


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('weight',torch.full((4,),.5,dtype=torch.bfloat16))
        self.variance_epsilon=1e-6
        self.bias_loaded=False

    def forward(self,x):
        return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)
                +self.variance_epsilon)*self.weight).to(x.dtype)


class DsaImpl:
    case=None

    def _prepare_inputs_and_caches(self,attn,hidden_states,metadata,metadata_by_prefix):
        return hidden_states,hidden_states+1,None

    def forward(self,attn,positions,hidden_states,output=None):
        self.last=hidden_states
        if self.case=='profile':
            return output.zero_()
        x=hidden_states.clone() if self.case=='copy' else hidden_states
        if self.case=='raise':
            raise RuntimeError('real reader')
        n=len(x)-int(self.case=='truncated')
        self._prepare_inputs_and_caches(attn,x,Obj(swa=Obj(num_actual_tokens=n)),{})
        output.copy_(x)
        return output.clone() if self.case=='write_elsewhere' else output


class V1Text(Runner):
    def __init__(self):
        super().__init__()
        self.model=nn.Module()
        self.model.layers=nn.ModuleList([nn.Module()])
        d=self.model.layers[0]
        d.input_layernorm=Norm()
        d.use_sequence_parallel=False
        d.layer_idx=0
        d.self_attn=nn.Module()
        d.self_attn.v41_impl=DsaImpl()
        self.layer.forward=self.route

    def route(self,x):
        d=self.model.layers[0]
        self.x=x.to(torch.bfloat16)
        y=d.input_layernorm(self.x)
        return d.self_attn.v41_impl.forward(d.self_attn,None,y,torch.empty_like(y))


class V41Consumption(unittest.TestCase):
    def setUp(self):
        self.r=V1Text()
        self.layer=self.r.model.layers[0]
        self.p=Obj(num_scheduled_tokens={'a':1,'b':3},total_num_scheduled_tokens=4,
                   scheduled_spec_decode_tokens={})

    def start(self,mode):
        live=V41Norm(self.r,self.layer.input_layernorm,None,TEXT_MODES[mode],measure=True)
        live.attach()
        self.addCleanup(live.detach)
        return live

    def test_measured_dsa_twice_and_exact_detach(self):
        baseline=self.r.execute_model(self.p)
        for mode in ['norm_output','variance_over','variance_under']:
            live=self.start(mode)
            for _ in range(2):
                output=self.r.execute_model(self.p)
                x=self.r.x.float()
                expected=(baseline*256 if mode=='norm_output' else
                          (.5*x/(1e-6+(64 if mode=='variance_over' else 1/64)
                                 *x.square().mean(-1,keepdim=True)).sqrt()).to(baseline.dtype))
                self.assertTrue(torch.equal(output,expected))
            report=live.report()
            self.assertEqual(report['attempts']['hits'],2)
            self.assertEqual(report['readers'],4)
            self.assertEqual(report['examples']['2-multi']['detail']['metrics']['weight_offset'],0)
            live.detach()
            self.assertTrue(torch.equal(self.r.execute_model(self.p),baseline))

    def test_reject_false_reader_without_replay(self):
        live=self.start('variance_under')
        for i,case in enumerate(('profile','copy','truncated','write_elsewhere'),1):
            live.impl.case=case
            self.r.execute_model(self.p)
            report=live.report()
            self.assertEqual(report['attempts']['hits'],0)
            self.assertEqual(report['attempts']['failed']+report['rejected'],i)
        live.impl.case='raise'
        with self.assertRaisesRegex(RuntimeError,'real reader'):
            self.r.execute_model(self.p)
        self.assertIsNone(live.pending)

    def test_sequence_shard_change_blocks_before_replacement(self):
        baseline=self.r.execute_model(self.p)
        live=self.start('norm_output')
        self.layer.use_sequence_parallel=True
        self.assertTrue(torch.equal(self.r.execute_model(self.p),baseline))
        self.assertEqual(live.report()['first_failure'],'TEXT_REBOUND')
        self.assertEqual(live.report()['attempts']['failed'],1)
