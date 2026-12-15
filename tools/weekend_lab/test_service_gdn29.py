"""Row 15, non-speculative GDN. The state shift is independent of the product calculation."""
from dataclasses import replace
from types import SimpleNamespace as Obj
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fault_injection.b3 import service_gdn as g
from fault_injection.b3.service_alias import Owner, private_window, confirm_shift, equal_bits
from fault_injection.b3.service_catalogue import ALIAS, ALIAS_NAME, CONTRACTS
from fault_injection.b3.service_worker import Binding


class Gdn:
    def __init__(self):
        self.calls=0
        self.base=torch.arange(8*32).to(torch.bfloat16).view(8,32)
        self.kv_cache=[self.base[:,:12].view(8,3,4),self.base[:,12:28].view(torch.float32).view(8,2,2,2)]
        self.prefix=g.SITE
        self.kind='normal'

    def op(self,x,state,w,**kw):
        self.calls+=1
        if self.kind=='raises':
            raise RuntimeError('real failure')
        for i,slot in enumerate(kw['conv_state_indices'].tolist()):
            kw['out'][i].copy_(state[slot].sum(0))
            if self.kind!='no-write':
                state[slot,0].copy_(state[slot,1])
                state[slot,1].copy_(state[slot,2])
                state[slot,2].copy_(x[i])
        return kw['out']

    def _forward_core(self,x):
        n=self.meta.num_decodes
        if not n or self.kind=='bypass':
            return x
        slots=self.meta.non_spec_state_indices_tensor[:n]
        if self.kind=='wrong':
            slots=slots.flip(0)
        return sys.modules[g.GDN].causal_conv1d_update(
            x[:n],self.kv_cache[0],None,conv_state_indices=slots,
            query_start_loc=torch.arange(n+1),null_block_id=0,
            max_query_len=1,out=torch.empty_like(x[:n]))


class Runner:
    def __init__(self,layer):
        self.layer=layer
        self.model=Obj(get_submodule=lambda site:layer if site==g.SITE else None)
        self.req_states=Obj(req_id_to_index={})

    def prepare_inputs(self,s):
        ids=list(s.num_scheduled_tokens)
        self.req_states.req_id_to_index=dict(zip(ids,s.state_slots))
        counts=list(s.num_scheduled_tokens.values())
        starts=np.cumsum([0]+counts)
        p=torch.tensor(s.positions)
        loc=Obj(cache_indices=s.slots[:,None],query_start_loc=torch.tensor(starts))
        self.layer.meta=Obj(num_decodes=s.decodes,num_decode_tokens=s.decodes,
            num_prefills=len(ids)-s.decodes,num_actual_tokens=sum(counts),num_spec_decodes=0,
            non_spec_state_indices_tensor=s.slots,non_spec_decode_metadata=Obj(causal_conv1d=loc),
            non_spec_prefill_metadata=Obj(causal_conv1d=loc))
        return Obj(req_ids=ids,num_reqs=len(ids),idx_mapping_np=np.array(s.state_slots),
                   num_tokens=sum(counts),num_draft_tokens=0,num_scheduled_tokens=np.array(counts),
                   positions=p,query_start_loc_np=starts)

    def execute_model(self,s):
        batch=self.prepare_inputs(s)
        x=torch.arange(4*batch.num_tokens,dtype=torch.bfloat16).view(-1,4)+400
        return self.layer._forward_core(x)


def batch(pos=10,*,names=('a','b'),slots=(5,1),state=(2,0),mixed=False,fresh=()):
    counts=[1]*len(names)
    if mixed:
        counts[-1]=3
    return Obj(num_scheduled_tokens=dict(zip(names,counts)),state_slots=state,
               positions=[pos]*sum(counts),slots=torch.tensor(slots),decodes=len(names)-int(mixed),
               finished_req_ids=set(),scheduled_new_reqs=[Obj(req_id=k) for k in fresh])


class Bound(unittest.TestCase):
    def setUp(self):
        self.l=Gdn()
        self.r=Runner(self.l)
        self.op=self.l.op
        self.host=Obj(causal_conv1d_update=self.op,get_forward_context=lambda:
                      Obj(attn_metadata={g.SITE:self.l.meta}))
        mocks={g.GDN:self.host,g.FLA:Obj(),g.STABLE:Obj()}
        for ctx in (patch.dict(sys.modules,mocks),patch.object(g,'actual_entry')):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.binding=Binding(self.r,self.l,g.Q4Alias,Obj(get_npu_format=lambda t:2),
                             measure=True,role=ALIAS)
        self.stamp=dict(service='test',generation=1,owner='owner',action='enable')
        for phase in ('drained','applied'):
            self.binding.step(phase,self.stamp,ALIAS_NAME)
        self.live=self.binding.live
        self.addCleanup(self.detach)

    def detach(self):
        if self.binding.live is not None:
            for phase in ('drained','applied'):
                receipt=self.binding.step(phase,dict(self.stamp,action='disable'),ALIAS_NAME)
            self.assertTrue(receipt['idle_audit'] and receipt['bytes_verified'])
            self.assertIs(self.host.causal_conv1d_update,self.op)
            self.assertFalse(self.live.chain.last)
            self.assertNotIn('_forward_core',vars(self.l))

    def test_fresh_mixed_reorder_then_read(self):
        before=self.l.base.clone()
        self.r.execute_model(batch(8,names=('p',),state=(0,),slots=(3,),mixed=True))
        self.r.execute_model(batch(9,mixed=True))
        self.assertEqual(self.live.report()['attempts']['hits'],0)
        self.r.execute_model(batch(10,names=('b','a'),slots=(1,5),state=(0,2)))
        self.r.execute_model(batch(11))
        self.assertTrue(equal_bits(before,self.l.base))
        proof=self.live.report()
        self.assertEqual(proof['readback'],dict(writes=5,changed=5,reads=3,retired=0))
        self.assertEqual(proof['attempts']['hits'],2)
        self.assertEqual(proof['missing'],0)
        self.assertEqual(proof['phases'],dict(prefill_only=1,mixed=1,decode=2))
        self.assertEqual(self.l.calls,3)
        sample,=proof['examples']['2-single']['reads']
        self.assertEqual((sample['slot'],sample['position']),(5,10))
        self.assertEqual(sample['original'],sample['consumed'])
        self.assertNotEqual(sample['original'],sample['private'])
        self.detach()
        self.r.execute_model(batch(12))
        self.assertFalse(equal_bits(before,self.l.base))

    def test_no_cross_generation_or_slot_credit(self):
        for item in (batch(10),batch(11,fresh=('a','b')),batch(13),
                     batch(14,slots=(3,7)),batch(15,names=('c','d'),slots=(3,7)),
                     batch(16,names=('c','d'),slots=(3,7),state=(6,5))):
            self.r.execute_model(item)
        self.assertEqual(self.live.report()['readback']['reads'],0)

    def test_stale_slot_without_proven_readback(self):
        self.r.execute_model(batch())
        self.l.kv_cache[0][5].zero_()
        self.r.execute_model(batch(11))
        self.assertEqual(self.live.first_failure,'ALIAS_READBACK_DRIFT')
        self.assertEqual(self.live.report()['readback']['reads'],0)

    def test_wrong_indices_keep_native_call_once(self):
        self.l.kind='wrong'
        self.r.execute_model(batch())
        self.assertEqual(self.l.calls,1)
        self.assertEqual(self.live.first_failure,'ALIAS_STATE_SLOTS')
        self.assertEqual(self.live.report()['attempts']['failed'],1)

    def test_no_replay_on_native_or_postcheck_error(self):
        self.l.kind='no-write'
        self.r.execute_model(batch())
        self.assertEqual(self.l.calls,1)
        self.assertEqual(self.live.first_failure,'ALIAS_WRITER_UNPROVEN')
        self.l.kind='raises'
        with self.assertRaises(RuntimeError):
            self.r.execute_model(batch(11))
        self.assertEqual(self.l.calls,2)
        self.assertEqual(self.live.first_failure,'ALIAS_WRITER_UNPROVEN')

    def test_operator_error_is_not_replayed(self):
        self.l.kind='raises'
        with self.assertRaises(RuntimeError):
            self.r.execute_model(batch())
        self.assertEqual(self.l.calls,1)

    def test_bypass(self):
        self.l.kind='bypass'
        self.r.execute_model(batch())
        self.assertEqual(self.live.first_failure,'ALIAS_DECODE_BYPASS')


class Slots(unittest.TestCase):
    def test_contract_storage_and_budget(self):
        v=Gdn()
        conv,ssm=v.kv_cache
        g.layout(conv,ssm)
        with self.assertRaisesRegex(ValueError,'OVERLAP'):
            g.layout(conv,v.base[:,:16].view(torch.float32).view(8,2,2,2))
        with self.assertRaises(ValueError):
            replace(CONTRACTS[ALIAS_NAME],gain=2)
        for slots,limit in (((5,),3),((0,),1000),((1,1),1000),((8,),1000)):
            with self.assertRaises(ValueError):
                private_window(conv,[Owner(str(i),i,s,8) for i,s in enumerate(slots)],budget=limit)
        owners=[Owner('x',3,6,8)]
        saved,scratch=private_window(conv,owners,budget=256)
        self.assertTrue(equal_bits(saved[0],scratch[6]))
        self.assertFalse(scratch[:6].any())
        x=torch.tensor([[1,2,3,4]],dtype=conv.dtype)
        scratch[6]=torch.cat((saved[0,1:],x))
        conv[6,1].zero_()
        with self.assertRaisesRegex(ValueError,'ORIGINAL_DRIFT'):
            confirm_shift(conv,scratch,owners,saved,x)

class AscendGatedDeltaNetAttention:
    def forward(self):
        return self._forward_core()

    def _forward_core(self):
        return 1


class GdnBindingTests(unittest.TestCase):
    def setUp(self):
        cls=AscendGatedDeltaNetAttention

        class QwenGatedDeltaNetAttention:
            prefix=g.SITE
            forward=cls.forward
            _forward_core=cls._forward_core

        self.model=QwenGatedDeltaNetAttention
        self.layer=self.model()
        self.context={g.SITE:self.layer}
        self.runner=Obj(compilation_config=Obj(static_forward_context=self.context))
        self.modules={g.BASE:Obj(QwenGatedDeltaNetAttention=self.model),
                      g.MODEL:Obj(QwenGatedDeltaNetAttention=self.model),
                      g.PATCH:Obj(_GDN_PATCH_TARGET=self.model,AscendGatedDeltaNetAttention=cls)}

    def resolve(self):
        return g.core_identity(self.runner,self.layer,sys.modules[__name__],self.modules)

    def test_ascend_installed_on_upstream(self):
        self.assertNotIsInstance(self.layer,AscendGatedDeltaNetAttention)
        self.assertEqual(self.resolve()['layer'],g.BASE+'.QwenGatedDeltaNetAttention')
        self.assertEqual(self.layer.forward(),1)

    def test_same_name_different_class(self):
        self.modules[g.PATCH]._GDN_PATCH_TARGET=type(self.model.__name__,(),{})
        with self.assertRaisesRegex(ValueError,'ALIAS_GDN_PROVIDER'):
            self.resolve()

    def test_stale_context(self):
        self.context[g.SITE]=self.model()
        with self.assertRaisesRegex(ValueError,'ALIAS_GDN_CONTEXT'):
            self.resolve()

    def test_bound_method_from_foreign_object(self):
        self.layer._forward_core=self.model()._forward_core
        with self.assertRaisesRegex(ValueError,'ALIAS_GDN_METHOD:_forward_core'):
            self.resolve()

    def test_replaced_forward(self):
        self.model.forward=lambda self:1
        with self.assertRaisesRegex(ValueError,'ALIAS_GDN_METHOD:forward'):
            self.resolve()
