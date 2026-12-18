"""V1 shared temporary operands in the installed controller binding."""
from copy import deepcopy
import os
from unittest import TestCase
from unittest.mock import patch

import torch

import test_shared_prebound as fixture
from test_projection_snapshots import stamp
from dcatpfi_tools import service_dedicated_worker as worker
from fault_injection.b3 import service_shared_inputs as impl
from fault_injection.b3.service_catalogue import CONTRACTS


class SharedInputs(TestCase):
    def setUp(self):
        fixture.SharedLease.setUp(self)
        self.enterContext(patch.dict(os.environ,DCAT_DEDICATED_TASK='v41-shared-inputs'))

    def simulated(self,rank=0,capacity=1):
        a=fixture.sim(rank,capacity)
        a.inv=impl.Inventory(a.runner,a.identity,a.cache,a.ops,names=impl.BATCHED if capacity==8 else impl.NAMES,links=a.links)
        a.x=None
        a.seen=[]
        a.original=[]
        a.down=[]
        hidden=a.runner.vllm_config.model_config.hf_text_config.hidden_size
        def run(schedule):
            a.runner._prepare_inputs(schedule,a.runner.num_scheduled_tokens.np)
            a.x=x=torch.arange(3*hidden,dtype=torch.bfloat16).view(3,hidden)/4-2.25
            for layer in a.layers:
                layer.mlp.experts.forward(x)
            return x

        def prepare(obj,x):
            q,s=x.round().to(torch.int8),torch.ones(len(x))
            a.original.append((q,q.clone()))
            return q,s

        def mm(q,w,k,*,pertoken_scale,output_dtype):
            role='gate' if output_dtype==torch.int32 else 'down'
            a.seen.append((role,q.data_ptr(),q.clone(),pertoken_scale))
            return torch.ones(len(q),w.shape[1],dtype=output_dtype)

        def activation(**kw):
            q=torch.arange(len(kw['x'])*3,dtype=torch.int8).view(-1,3)
            a.seen.append(('activation',None,None,kw['activation_scale']))
            a.down.append((q,q.clone()))
            return q,torch.ones(len(q))
        a.runner.execute_model=run
        a.ops.npu_quant_matmul=mm
        self.enterContext(patch.object(fixture.Control,'_prepare_gate_up_input',prepare))
        self.enterContext(patch.object(torch.ops._C_ascend,'npu_dequant_swiglu_quant',activation))
        return a

    def arm(self,a,mode):
        name,=[n for n in a.inv.cohort if CONTRACTS[n].mode==mode]
        b=impl.ProducerBinding(a.runner,a.inv.targets[name],a.ops)
        opened=b.step('drained',stamp(),name)
        b.step('applied',stamp(),name)
        self.assertTrue(b.matches())
        def close():
            off=dict(stamp(),action='disable')
            b.step('drained',off,name)
            final=b.step('applied',off,name)
            self.assertTrue(final['restored'] and final['idle_audit'])
            self.assertEqual(final['operands'],opened['unmodified'])
        return b,close

    def test_operand_order_and_restore(self):
        self.assertIs(worker.projection_adapter(),impl)
        self.assertEqual(worker.scope(),impl.NAMES)
        self.assertEqual(len(impl.NAMES),6)
        for name in impl.NAMES:
            mode=CONTRACTS[name].mode
            with self.subTest(mode=mode):
                a=self.simulated()
                b,close=self.arm(a,mode)
                try:
                    for _ in range(2):
                        a.runner.execute_model(a.schedule)
                    rep=b.snapshot()
                    self.assertIsNone(rep['first_failure'])
                    self.assertEqual(rep['steps'],2)
                    self.assertEqual(rep['readers'],16)
                    self.assertGreater(rep['attempts']['hits'],0)
                    ev=rep['events']
                    if mode=='previous':
                        self.assertEqual(ev['eligible_pairs'],16)
                        self.assertEqual(ev['restored_rows'],ev['borrowed_rows'])
                        for i,values in enumerate((a.original,a.down)):
                            for seen,(orig,saved) in zip(a.seen[i*2::3],values,strict=True):
                                self.assertEqual(seen[1],orig.data_ptr())
                                self.assertTrue(torch.equal(orig,saved))
                                self.assertTrue(torch.equal(seen[2][1],saved[0]))
                                self.assertTrue(torch.equal(seen[2][2],saved[2]))
                    elif mode=='transfer':
                        self.assertEqual(ev['scaled_rows'],48)
                        for role,_,_,scale in a.seen:
                            if role=='gate':
                                self.assertIsNone(scale)
                            else:
                                self.assertTrue(torch.equal(scale,torch.full((3,),CONTRACTS[name].gain)))
                    else:
                        self.assertEqual(ev['fused_source_unavailable'],8)
                        self.assertEqual(rep['affected'],['gate'])
                        self.assertEqual(len(rep['changed_rows']),4)
                        for seen,(orig,saved) in zip(a.seen[2::3],a.down,strict=True):
                            self.assertTrue(torch.equal(orig,saved) and torch.equal(seen[2],orig))
                finally:
                    close()

    def test_real_batched_gate_and_negative_single(self):
        from dcatpfi_tools.service_dedicated_single import trial_capacity
        os.environ['DCAT_DEDICATED_TASK']='v41-batched-shared'
        self.assertEqual(trial_capacity(False),8)
        self.assertIs(worker.projection_adapter(),impl)
        self.assertEqual(worker.scope(),impl.BATCHED)
        a=self.simulated(capacity=8)
        b,close=self.arm(a,'shared_int8')
        try:
            a.runner.execute_model(a.schedule)
            first=b.snapshot()
            self.assertEqual(first['attempts']['hits'],4)
            s,=first['batch_axis']['steps']
            self.assertEqual(s['scheduled'],[2,1])
            self.assertEqual(s['retained'],[2,1])
            for i,call in enumerate(s['reads']):
                self.assertEqual(call[:5],[i,i,'direct',3,1])
                self.assertEqual(call[5],dict(gate=3))
                self.assertTrue(min(call[6])>0)
            a.runner.input_batch.req_ids=['x']
            a.runner.input_batch.num_reqs=1
            a.runner.input_batch.req_id_to_index={'x':0}
            a.runner.num_scheduled_tokens.np=a.runner.num_scheduled_tokens.np[:1]
            a.runner.num_scheduled_tokens.np[0]=3
            a.runner.query_start_loc.np[1]=3
            a.runner.req_indices.np[:3]=0
            a.schedule.num_scheduled_tokens={'x':3}
            a.runner.execute_model(a.schedule)
            last=b.snapshot()
            self.assertIsNone(last['first_failure'])
            self.assertEqual(last['events']['NOT_CO_SCHEDULED'],4)
            self.assertEqual(last['attempts']['hits'],4)
            self.assertEqual(last['attempts']['consumed'],16)
            self.assertTrue(all(row[5:]==[{'gate':0},[0,0]]
                                for row in last['batch_axis']['steps'][1]['reads']))
        finally:
            close()
        with self.assertRaisesRegex(ValueError,'SHARED_LOCAL_PROFILE'):
            impl.Inventory(a.runner,a.identity,a.cache,a.ops,names=impl.NAMES,links=a.links)

    def test_borrow_rollback_on_operator_exception(self):
        a=self.simulated()
        def fail(*args,**kw):
            raise RuntimeError('OP_FAILED')
        a.ops.npu_quant_matmul=fail
        b,close=self.arm(a,'previous')
        with self.assertRaisesRegex(RuntimeError,'OP_FAILED'):
            a.runner.execute_model(a.schedule)
        self.assertTrue(torch.equal(*a.original[0]))
        self.assertTrue(b.snapshot()['recovery_required'])
        with self.assertRaisesRegex(ValueError,'PENDING_UNDO'):
            close()
        # The fixture has no device. Remove test-local wrappers after verifying isolation.
        b.live.dispatch.uncertain=False
        b.live.detach()

    def test_wrong_scale_rejected_before_replacement(self):
        a=self.simulated()
        def wrong(obj,x):
            gate=obj.layer.gate_up_proj
            q,_=obj._prepare_gate_up_input(x)
            return obj.ops.npu_quant_matmul(q,gate.weight,gate.weight_scale,
                                           pertoken_scale=torch.ones(len(x)),output_dtype=torch.int32)
        with patch.object(fixture.Control,'_run_a8_int_mlp',wrong):
            b,_=self.arm(a,'previous')
            try:
                with self.assertRaises((ValueError,RuntimeError)):
                    a.runner.execute_model(a.schedule)
                self.assertTrue(torch.equal(*a.original[0]))
                self.assertEqual(b.snapshot()['readers'],0)
            finally:
                b.live.detach()

    def test_transfer_cannot_bypass_gate_identity(self):
        a=self.simulated()
        def wrong(obj,x):
            g,d=obj.layer.gate_up_proj,obj.layer.down_proj
            q,s=obj._prepare_gate_up_input(x)
            y=obj.ops.npu_quant_matmul(q,g.weight,g.weight_scale,pertoken_scale=None,
                                       output_dtype=torch.int32)
            q,s=torch.ops._C_ascend.npu_dequant_swiglu_quant(
                x=y,weight_scale=g.weight_scale_fp32,activation_scale=s.clone(),
                activate_left=True,quant_mode=1,swiglu_mode=1)
            return obj.ops.npu_quant_matmul(q,d.weight,d.weight_scale,pertoken_scale=s,
                                            output_dtype=torch.bfloat16)
        with patch.object(fixture.Control,'_run_a8_int_mlp',wrong):
            b,close=self.arm(a,'transfer')
            try:
                a.runner.execute_model(a.schedule)
                self.assertIn('ACTIVATION_OPERANDS',b.snapshot()['first_failure']['reason'])
                self.assertEqual(b.snapshot()['readers'],0)
                self.assertTrue(all(torch.all(scale==1) for _,_,_,scale in a.seen if scale is not None))
            finally:
                close()

    def test_padded_read_and_zero_fused_factor(self):
        a=self.simulated()
        def swiglu(**kw):
            n=len(kw['x'])
            q=torch.arange((n+1)*3,dtype=torch.int8).view(n+1,3)[:n]
            s=torch.ones(n+2)[1:n+1]
            s[-1]=0
            return q,s
        with patch.object(torch.ops._C_ascend,'npu_dequant_swiglu_quant',swiglu):
            b,close=self.arm(a,'transfer')
            try:
                a.runner.execute_model(a.schedule)
                r=b.snapshot()
                self.assertIsNone(r['first_failure'])
                self.assertEqual(set(r['packet_facts']),{'zero_down','view_code','view_scale'})
                self.assertEqual(r['events']['scaled_rows'],20)
                self.assertEqual(r['events']['zero_multipliers'],4)
                self.assertTrue(all(s[-1]==0 for role,_,_,s in a.seen if role=='down'))
            finally:
                close()
            b,close=self.arm(a,'previous')
            try:
                a.runner.execute_model(a.schedule)
                self.assertIn('BORROW_VIEW',b.snapshot()['first_failure']['reason'])
                self.assertEqual(b.snapshot()['readers'],0)
            finally:
                close()

    def test_singleton_no_borrow_and_invalid_factors(self):
        from types import SimpleNamespace as NS
        q=torch.zeros((2,3),dtype=torch.int8)[1:]
        c=NS(local=NS(previous=()),role=3,physical=NS(layer=3),rows=1,
             q=q,s=torch.tensor([0.]),phase='down')
        info={}
        spec=NS(mode='previous')
        impl.packet(c,set(),spec,info)
        self.assertFalse(info['view_code']['borrow'])
        self.assertEqual(info['zero_down']['count'],1)
        c.phase='gate'
        with self.assertRaisesRegex(ValueError,'ZERO_GATE'):
            impl.packet(c,set(),spec,{})
        c.phase='down'
        for scale in (float('inf'),float('nan'),-1.0):
            c.s.fill_(scale)
            with self.assertRaisesRegex(ValueError,'FACTOR'):
                impl.packet(c,set(),spec,{})
        c.s.fill_(1.)
        with self.assertRaisesRegex(ValueError,'PROTECTED'):
            impl.packet(c,{impl.storage(c.q)},spec,{})

    def test_peer_scope(self):
        peers=[self.simulated(i) for i in range(2)]
        for name in impl.NAMES:
            records=[deepcopy(v.inv.targets[name].facts) for v in peers]
            impl.verify_group(records,[0,1])
            with self.assertRaises(ValueError):
                impl.shared.verify_group(records,[0,1])
            records[0]['dispatch']['affected']=[]
            with self.assertRaises(ValueError):
                impl.verify_group(records,[0,1])
