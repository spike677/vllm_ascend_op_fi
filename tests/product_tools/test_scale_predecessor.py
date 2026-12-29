"""QSA single-reader scale attribution at the actual DP binding boundary."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_qsa_replicas as fixture
from test_projection_events import dq, qmm
from fault_injection.b3 import service_qsa_replicas as replica
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_scale_history import predecessor


class ScaleEdge(unittest.TestCase):
    def setUp(self):
        base = fixture.Replicas()
        base.setUp()
        self.addCleanup(base.doCleanups)
        build = base.rig.build
        self.reads = []
        self.fail_index = False
        self.name = replica.SCALE_PREDECESSOR

        def rig(rank):
            f, result = build(rank)
            f.runner.prepare_inputs = self.prepare
            f.ops.npu_dynamic_quant = self.quant
            f.ops.npu_quant_matmul = self.matmul
            return f, result
        if self._testMethodName=='test_single_engine_tp':
            self.f, self.inv = build(0,replica.local.READERS+(self.name,))
            self.runner=self.f.runner
            self.runner.prepare_inputs=self.prepare
            self.f.ops.npu_dynamic_quant=self.quant
            self.f.ops.npu_quant_matmul=self.matmul
            previous=self.runner.execute_model
            self.runner.execute_model=lambda sched,**kwargs: previous(sched)
        else:
            with patch.object(base.rig, 'build', side_effect=rig):
                self.f, self.inv = base.make(0,replica.QUERY_NAMES,capacity=32)
        self.runner = self.f.runner
        self.layers=len(self.f.layers)
        self.order={id(m.weight):(i,k) for i,pair in enumerate(self.f.layers) for k,m in enumerate(pair)}
        binding=replica.local.ProducerBinding if self.inv.method==replica.local.METHOD else replica.ProducerBinding
        self.binding = binding(self.runner,self.inv.targets[self.name],self.f.ops)
        self.enter(1)
        self.addCleanup(self.stop)

    def enter(self, generation):
        self.stamp = dict(service='q',owner='tester',generation=generation,action='enable')
        self.binding.step('drained',self.stamp,self.name)
        self.binding.step('applied',self.stamp,self.name)
        self.history = self.binding.live.dispatch.history

    def stop(self):
        if self.binding.live is None:
            return
        self.stamp['action']='disable'
        self.binding.step('drained',self.stamp,self.name)
        off = self.binding.step('applied',self.stamp,self.name)
        self.assertIs(off['scale_history_released'],True)
        self.assertTrue(off['bytes_verified'] and off['idle_audit'])
        self.assertFalse(self.history.last or self.history.pending or self.history.lifetimes)
        return off

    def prepare(self,batch):
        counts = list(batch.num_scheduled_tokens.values())
        return NS(req_ids=list(batch.num_scheduled_tokens),idx_mapping_np=np.array(batch.slots),
                  num_reqs=len(counts),num_tokens=batch.length,num_draft_tokens=0,
                  num_scheduled_tokens=np.array(counts),query_start_loc_np=np.cumsum([0,*counts]),
                  positions=batch.positions)

    def quant(self,x,*,dst_type):
        idx=len(self.reads)//2
        x[:,0]=x.new_tensor(([v*(idx+1) for v in self.values] + [1024])[:len(x)])
        x[:,1]=1
        self.raw=dq(x.float())
        self.original=tuple(t.clone() for t in self.raw)
        return self.raw

    def matmul(self,x1,x2,scale,*,pertoken_scale):
        count=len(x1)
        idx,kind=self.order[id(x2)]
        self.assertEqual(idx,len(self.reads)//2)
        main = not kind
        self.assertEqual(x1.data_ptr(),self.raw[0].data_ptr())
        self.assertTrue(torch.equal(x1,self.original[0][:count]))
        self.assertTrue(torch.equal(self.raw[1],self.original[1]))
        if not main or not self.f.shared:
            self.assertEqual(pertoken_scale.data_ptr(),self.raw[1].data_ptr())
            if not main and self.fail_index and idx==self.layers-1:
                raise RuntimeError('second reader failed')
        else:
            self.assertNotEqual(pertoken_scale.data_ptr(),self.raw[1].data_ptr())
            self.assertEqual((pertoken_scale[-1]*127).item(),1024)
        output = qmm(x1,x2,scale,pertoken_scale=pertoken_scale)
        original = qmm(x1,x2,scale,pertoken_scale=self.raw[1][:count])
        self.reads.append((main,(pertoken_scale*127).tolist(),not torch.equal(output,original)))
        return output

    def step(self,*seq,new=(),finished=(),preempted=(),dummy=False):
        sizes={k:len(values) for k,slot,start,values in seq}
        self.values=[v for k,slot,start,values in seq for v in values]
        slots=[slot for k,slot,start,values in seq]
        pos=[start+i for k,slot,start,values in seq for i in range(len(values))]
        n=sum(sizes.values())
        sched=NS(length=n,total_num_scheduled_tokens=n,num_scheduled_tokens=sizes,
                 preempted_req_ids=set(preempted),finished_req_ids=set(finished),
                 scheduled_new_reqs=[NS(req_id=k) for k in new],
                 slots=slots,positions=torch.tensor(pos+[-1]))
        self.runner.req_states.req_id_to_index=dict(zip(sizes,slots))
        self.reads.clear()
        self.runner.execute_model(sched,dummy_run=dummy)
        sched.positions.fill_(-99)
        if n:
            self.assertEqual([r[0] for r in self.reads],[True,False]*self.layers)
            for i in range(self.layers):
                self.assertEqual(self.reads[2*i+1][1:],([v*(i+1) for v in self.values],False))
                self.assertEqual(self.reads[2*i][1][:-1],[v*(i+1) for v in self.reads[0][1][:-1]])
            self.raw[1].fill_(555)
            return self.reads[0][1][:-1]

    def test_show_uses_independent_handler(self):
        from dcatpfi_tools import b3_cli
        from fault_injection.b3.service_catalogue import describe
        recipe=describe(self.name,'q4',site='qsa-readers')
        self.assertEqual(recipe['handler'],'previous_scale')
        result=dict(exit_code=0,ranks=[dict(rank=r,value=dict(supported=True,recipe=recipe))
                                        for r in (0,1)])
        with patch.object(b3_cli,'environment_state',return_value=({'allowed':True},'ready')):
            lines=b3_cli._render(NS(verb='show',name='quant.previous_token_scale'),result)
        self.assertIn('主投影激活尺度错位',lines[0])
        self.assertIn(recipe['relation'],lines[1])

    def test_single_engine_tp(self):
        self.assertEqual(self.inv.identity['tp'],[0,1])
        self.assertEqual(self.step(('a',0,0,[1,2,4]),('b',1,0,[16])),[1,1,2,16])
        self.assertEqual(self.step(('b',1,1,[32]),('a',0,3,[8])),[16,4])
        rep=self.binding.snapshot()
        self.assertEqual(rep['events']['cross_changed'],2*self.layers)
        self.assertEqual(len(rep['scale_history']['producers']),self.layers)
        self.assertTrue(all(p['changed_scale']==4 for p in rep['scale_history']['producers'].values()))

    def test_reorder_and_clean(self):
        self.assertEqual(self.step(('a',3,0,[1,2,4]),('b',31,0,[16])),[1,1,2,16])
        self.assertTrue(self.reads[0][2])
        self.assertEqual(self.step(('b',31,1,[32]),('a',3,3,[8])),[16,4])
        self.assertEqual(self.step(('a',3,4,[32]),('b',31,2,[32])),[8,32])
        rep=self.binding.snapshot()
        e=rep['events']
        self.assertEqual([e[k] for k in ('no_donor','same_scale','changed_scale','cross_step',
                                         'cross_changed','target_rows','control_rows')],[n*self.layers for n in (2,1,5,4,3,8,8)])
        self.stop()
        self.enter(2)
        self.assertEqual(self.step(('a',3,5,[16])),[16])

    def test_lifetimes(self):
        self.step(('a',0,0,[1]),('b',1,0,[2]))
        self.step(('b',1,1,[4]))
        self.assertEqual(self.step(('a',0,1,[8])),[1])
        self.assertEqual(self.step(('a',0,2,[16]),new=['a']),[16])
        self.assertEqual(self.step(('a',0,4,[32])),[32])
        self.assertEqual(self.step(('a',0,3,[16])),[16])
        self.step(preempted=['a'],finished=['b'])
        self.assertFalse(self.history.last)
        self.assertEqual(self.step(('a',0,4,[1])),[1])
        self.assertEqual(self.step(('z',0,5,[2])),[2])
        self.assertEqual(self.step(('z',2,6,[4])),[4])
        self.f.shared=False
        self.assertEqual(self.step(('z',2,7,[8])),[8])
        self.f.shared=True
        self.assertEqual(self.step(('z',2,8,[16])),[16])

    def test_failure(self):
        self.step(('a',1,1,[1]))
        self.fail_index=True
        with self.assertRaisesRegex(RuntimeError,'second reader failed'):
            self.step(('a',1,2,[2]))
        self.assertFalse(self.history.pending or self.history.last)
        self.binding.live.detach()
        self.binding.live=None

    def test_long_after_sampling(self):
        for i in range(161):
            rows=[(str(j),j,i,[1+(i%2)]) for j in range(32)]
            result=self.step(*rows[::1 if i%2 else -1])
            self.assertEqual(result,[1 if not i else 2-(i%2)]*32)
        rep=self.binding.snapshot()
        self.assertEqual(rep['events']['changed_scale'],5120*self.layers)
        self.assertEqual(rep['scale_history']['retained'],32*self.layers)
        self.assertTrue(rep['replica_axis']['omitted']>0)

    def test_negative_scales_and_missing(self):
        x=torch.tensor([1.,0.,float('nan'),4.,8.,8.,16.,float('inf')]).reshape(-1,1)
        r=predecessor(x,torch.arange(7),[Span('a',0,7)],{})
        self.assertEqual([r.counts[k] for k in ('no_donor','invalid_scale','same_scale','changed_scale')],
                         [1,3,1,2])
        self.assertTrue(torch.equal(r.operand[:4].view(torch.int32),x[:4].view(torch.int32)))
        self.assertEqual(r.operand[4:,0].tolist(),[4,8,8,float('inf')])
