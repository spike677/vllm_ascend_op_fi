"""D032 V2 step compatibility, exercised without an engine."""
from types import SimpleNamespace as Obj
import unittest

import numpy as np
import torch

from fault_injection.b3.quant_squeeze import Squeeze
from fault_injection.b3.quant_squeeze_v2 import SqueezeV2


class Runner:
    def __init__(self):
        self.req_states = Obj(req_id_to_index={})
        self.proj = Obj(weight=torch.eye(4,dtype=torch.int8),weight_scale=torch.ones(4))
        self.fail = False
        self.calls = 0
        self.ops = Obj(npu_dynamic_quant=self.dq,npu_quant_matmul=self.qmm)

    def dq(self,x,**kwargs):
        sc = x.abs().amax(1)/127
        return torch.round(x/sc[:,None]).to(torch.int8),sc

    def qmm(self,x1,x2,scale,*,pertoken_scale):
        self.calls += 1
        if self.fail:raise RuntimeError('NATIVE')
        return x1.float()*pertoken_scale[:,None]

    def prepare_inputs(self,scheduler):
        planned=scheduler.num_scheduled_tokens
        n=len(planned)
        self.req_states.req_id_to_index={key:i for i,key in enumerate(planned)}
        return Obj(num_reqs=n,req_ids=list(planned),num_tokens=sum(planned.values()),num_draft_tokens=0,
                   num_scheduled_tokens=np.array(list(planned.values())),idx_mapping_np=np.arange(n),
                   query_start_loc_np=np.cumsum([0,*planned.values()]))

    def execute_model(self,scheduler,invalid=False):
        self.prepare_inputs(scheduler)
        n=sum(scheduler.num_scheduled_tokens.values())
        source=torch.tensor([[1.,2.,4.,-100.]]).repeat(n+1,1)
        source[n-1,3]=-500
        source[n,3]=-900
        extra={'smooth_scales':torch.ones(1)} if invalid else {}
        q,s=self.ops.npu_dynamic_quant(source,**extra)
        return self.ops.npu_quant_matmul(q,self.proj.weight,self.proj.weight_scale,pertoken_scale=s)


class Binding(unittest.TestCase):
    def setUp(self):
        self.r=Runner()
        self.h=SqueezeV2(self.r,self.r.proj,self.r.ops,Squeeze('shared_7'),measure=True)
        self.one=Obj(num_scheduled_tokens={'first':3})
        self.two=Obj(num_scheduled_tokens={'first':1,'second':2})
        self.eight=Obj(num_scheduled_tokens={str(i):i+1 for i in range(8)})

    def test_reload_reuse_padding_and_persistence(self):
        for iteration in range(2):
            gold=self.r.execute_model(self.two)
            active=SqueezeV2(self.r,self.r.proj,self.r.ops,Squeeze('shared_int8'),measure=True)
            active.attach()
            self.assertTrue(torch.equal(self.r.execute_model(self.one),gold))
            for i in range(8):
                current=self.r.execute_model(self.two)
                self.assertTrue(torch.equal(current[-1],gold[-1]))
                self.assertFalse(torch.equal(current[0],gold[0]))
                self.r.execute_model(self.eight)
            active.detach()
            x=active.report()
            self.assertTrue(x['idle'])
            self.assertEqual(x['steps'],17)
            self.assertEqual(x['padding'],17)
            self.assertEqual(x['attempts']['hits'],16)
            self.assertEqual(x['skipped'],{'NOT_CO_SCHEDULED':1})
            self.assertEqual(len(x['examples']),3)
            self.assertNotIn('first',repr(x['examples']))
            self.assertNotIn('prepare_inputs',vars(self.r))
            self.assertEqual(len(active.stats.history),4)
            self.assertTrue(torch.equal(self.r.execute_model(self.two),gold))

    def test_missing_current_pair_cannot_reuse(self):
        gold=self.r.execute_model(self.two)
        self.h.attach()
        self.r.execute_model(self.two)
        out=self.r.execute_model(self.two,invalid=True)
        self.assertTrue(torch.equal(out,gold))
        self.assertEqual(self.h.report()['first_failure'],'D032_CURRENT_BATCH_PAIR_MISSING')
        self.assertEqual(self.r.calls,3)
        self.h.detach()

    def test_never_replay_native_failure(self):
        self.r.fail=True
        self.h.attach()
        with self.assertRaisesRegex(RuntimeError,'NATIVE'):self.r.execute_model(self.two)
        self.assertEqual(self.r.calls,1)
        self.assertIsNone(self.h.pending)
        self.assertIsNone(self.h.frame)
        self.assertEqual(self.h.report()['attempts']['failed'],1)
        self.h.detach()

    def test_foreign_binding_and_duplicate(self):
        self.h.attach()
        with self.assertRaisesRegex(ValueError,'D032_BUSY'):
            SqueezeV2(self.r,self.r.proj,self.r.ops,Squeeze('control')).attach()
        old=self.r.ops.npu_quant_matmul
        self.r.ops.npu_quant_matmul=self.r.qmm
        with self.assertRaisesRegex(ValueError,'D032_BINDING_CHANGED'):self.h.detach()
        self.r.ops.npu_quant_matmul=old
        self.h.detach()
        self.assertTrue(self.h.report()['idle'])

    def test_restore_partial_install(self):
        del self.r.ops.npu_quant_matmul
        with self.assertRaises(AttributeError):self.h.attach()
        self.assertNotIn('execute_model',vars(self.r))
        self.assertTrue(self.h.report()['idle'])


if __name__=='__main__':unittest.main()
