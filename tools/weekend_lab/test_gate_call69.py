"""CPU witnesses for the actual shared activation and its fused Down consumer."""
from collections import Counter
import hashlib
import threading
import unittest
from types import SimpleNamespace as NS

import torch

from fault_injection.b3.quant_squeeze_join import SqueezeCounters
from fault_injection.b3.service_catalogue import CONTRACTS, GATE_NAME
from fault_injection.b3.service_gate_call import GateCall


def prepared(fused=False, member=0, rows=2, total=None):
    t=torch.tensor([[7,5,3,11]]*rows,dtype=torch.int32 if fused else torch.bfloat16)
    up=NS(weight_scale_fp32=torch.ones(4))
    down=NS(weight=torch.ones(2,3),weight_scale=torch.ones(3))
    spec=CONTRACTS[GATE_NAME]
    n=total or rows
    frame=({'request_ids':['x'],'token_row_ranges':{'x':[0,n]},
            'status':'OBSERVED','token_row_status':'OBSERVED'},{'x':n})
    live=NS(thread=threading.get_ident(),frame=frame,pending=None,stats=SqueezeCounters(),
            first_failure=None,measure=True,spec=spec,fused=fused,member=member,tp=2,
            dispatch='A8_INT_FUSED' if fused else 'LINEAR_WRAPPER',
            layout='SHARED_EXPERT_DATA_PARALLEL_ONLY' if total else 'TENSOR_PARALLEL',
            hidden=3,width=4,steps=1,trace=hashlib.sha256(),examples={},batches=Counter(),
            coverage=dict(expected=[0,0],valid=0,changed=0,parts=0,empty=0),
            completed=0,padding=0,model='v41' if fused else 'q4',bound=lambda:True,
            module=NS(gate_up_proj=up,down_proj=down))
    submit=NS(gate_up=t,hidden_states=torch.ones(rows,3,dtype=torch.bfloat16),
              gate_up_input_scale=torch.ones(rows),path=NS(name=live.dispatch),
              local_dp_metadata=(n,(-n)%2) if total else None)
    return GateCall(live),submit


class GateConsumer(unittest.TestCase):
    def test_real_float_consumer_receives_temporary_gate_and_preserves_up(self):
        p,s=prepared()
        seen=[]
        def silu(t):
            seen.append(t)
            return torch.nn.functional.silu(t[:,:2])*t[:,2:]
        def stage(item,milestones):
            return torch.cat((p.activation(silu,item.gate_up),torch.zeros(2,1,dtype=torch.bfloat16)),1)
        baseline=s.gate_up.clone()
        for _ in range(2):
            p.finish_shared(stage,s,None)
            self.assertIsNone(p.live.pending)
        self.assertTrue(torch.equal(s.gate_up,baseline))
        self.assertEqual([v[0].tolist() for v in seen],[[4,4,3,11]]*2)
        self.assertEqual(p.live.stats.counts['hits'],2)
        self.assertEqual(p.live.stats.counts['consumed'],2)
        self.assertEqual(len(p.live.examples),1)

    def test_replicated_and_sharded_operand_identity(self):
        from fault_injection.b3.service_gate import gate_replica
        a={'weight':dict(sha256='a'*64,dtype='torch.bfloat16',shape=[2,4])}
        b={'weight':dict(a['weight'],sha256='e'*64)}
        for mode,same in (('TENSOR_PARALLEL',True),('SHARED_EXPERT_DATA_PARALLEL_ONLY',False)):
            self.assertEqual(gate_replica(mode,a)==gate_replica(mode,b),same)

    def test_fused_actual_codes_and_per_token_scales(self):
        for mode in ('ok','wrong_uid','codes_copied','wrong_scales','missing','input_mismatch'):
            p,s=prepared(True)
            observed=[]
            def kernel(**kwargs):
                observed.append(kwargs['x'].clone())
                return kwargs['x'][:,:2].to(torch.int8),torch.ones(2)
            def stage(item,milestones):
                args=dict(x=item.gate_up,weight_scale=p.live.module.gate_up_proj.weight_scale_fp32,
                          activation_scale=s.gate_up_input_scale,activate_left=True,
                          quant_mode=1,swiglu_mode=1)
                if mode=='wrong_uid':
                    args['weight_scale']=args['weight_scale'].clone()
                if mode=='input_mismatch':
                    args['x']=args['x'].clone()
                x,scale=p.activation(kernel,**args)
                if mode=='codes_copied':
                    x=x.clone()
                if mode=='wrong_scales':
                    scale=scale.clone()
                if mode=='missing':
                    return s.hidden_states
                def real_qmm(a,b,c,*,pertoken_scale):
                    return (a.float()@b*pertoken_scale[:,None]*c).bfloat16()
                down=p.live.module.down_proj
                return p.down_qmm(real_qmm,x,down.weight,down.weight_scale,pertoken_scale=scale)
            y=p.finish_shared(stage,s,None)
            self.assertEqual(len(observed),1)
            self.assertEqual(p.live.stats.counts['hits'],int(mode=='ok'))
            self.assertEqual(p.live.stats.counts['failed'],int(mode!='ok'))
            self.assertEqual(p.live.stats.counts['attempts'],1)
            self.assertIsNone(p.live.pending)
            self.assertEqual(s.gate_up[0].tolist(),[7,5,3,11])
            if mode in ('wrong_uid','input_mismatch'):
                self.assertTrue(torch.equal(observed[0],s.gate_up))
            if mode=='ok':
                self.assertEqual(y.tolist(),[[8,8,8]]*2)
                m=p.live.stats.history[-1]['metrics']
                self.assertEqual(m['consumer'],'npu_dequant_swiglu_quant')
                self.assertTrue(m['down'] and m['scale'])

    def test_empty_shard_is_not_a_hit_and_padding_is_unchanged(self):
        p,s=prepared(member=1,rows=1,total=1)
        seen=[]
        def stage(item,milestones):
            def silu(x):
                seen.append(x)
                return x[:,:2]
            p.activation(silu,item.gate_up)
            return s.hidden_states
        p.finish_shared(stage,s,None)
        self.assertIs(seen[0],s.gate_up)
        self.assertEqual(p.live.stats.counts['hits'],0)
        self.assertEqual(p.live.stats.skipped['EMPTY_SHARD'],1)

    def test_native_exception_escapes_without_second_execution(self):
        p,s=prepared()
        calls=[]
        def broken(x):
            calls.append(x)
            raise RuntimeError('kernel')
        with self.assertRaisesRegex(RuntimeError,'kernel'):
            p.finish_shared(lambda item,m:p.activation(broken,item.gate_up),s,None)
        self.assertEqual(len(calls),1)
        self.assertEqual(p.live.stats.counts['failed'],1)
        self.assertIsNone(p.live.pending)
