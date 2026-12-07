import copy
import sys
import types
import unittest
from unittest.mock import patch

import torch

from test_contract_topology import fixture
from test_collective_contract_observer import setup, distributed
from fault_injection.b3.collective_contracts import CollectiveContracts, NAME, review, bind, check_bound
from fault_injection.b3.foundation_binding import ZERO


def all_reduce(tensor,group_name): return tensor
def out_place(self,input_): return self.device_communicator.all_reduce(input_)


class CollectiveBindingTests(unittest.TestCase):
    def setUp(self):
        store=fixture(2);store.observe_failure('C24','NOT_OBSERVED')
        group,o=setup();group._all_reduce_out_place=types.MethodType(out_place,group)
        self.group=group
        r=types.SimpleNamespace(model=o.model,model_device=torch.device('cpu'),runner=o.runner,rank=0,boot_id=store.boot_id,owner=None,in_step=False,
            group=types.SimpleNamespace(members=(0,1)),comm_group=group,contract_store=store,
            target_cache={NAME:[('@tp',group)]},audit=lambda:dict(recovery_required=False,**{k:0 for k in ZERO}))
        for name in ('module_contracts','quant_contracts','parameter_contracts','logits_contracts','vision_contracts','rope_contracts','sampling_contracts'):
            setattr(r,name,types.SimpleNamespace(observer=None))
        r.collective_contracts=CollectiveContracts(r);r.exchange=lambda row:[row,dict(copy.deepcopy(row),rank=1)]
        original=types.MethodType(type(group).all_reduce,group)
        backend=(group,group.all_reduce,original,group.device_communicator.all_reduce,distributed)
        ps=types.ModuleType('vllm.distributed.parallel_state');ps._groups={group.unique_name:lambda:group};ps.all_reduce=all_reduce
        vd=types.ModuleType('vllm.distributed');vd.parallel_state=ps
        v=types.ModuleType('vllm');v.distributed=vd
        for p in (patch.dict(sys.modules,{'vllm':v,'vllm.distributed':vd,'vllm.distributed.parallel_state':ps}),
                patch('fault_injection.b3.collective_contracts.current'),patch('fault_injection.b3.collective_contracts.backend',return_value=backend)):
            p.start();self.addCleanup(p.stop)
        self.r=r

    def capture(self):
        p=self.r.collective_contracts;p.begin('baseline')
        with p.scope(types.SimpleNamespace(num_scheduled_tokens={'p':3})):
            self.group.all_reduce(torch.arange(24,dtype=torch.bfloat16).reshape(3,8))
        return review(p.stop())

    def test_actual_capture_binds_c24_only_and_identity_change_revokes(self):
        self.capture();before=copy.deepcopy(self.r.contract_store.bindings['C25']);bind(self.r)
        self.assertEqual(self.r.contract_store.bindings['C24']['status'],'PASS')
        self.assertEqual(self.r.contract_store.bindings['C25'],before)
        self.group.unique_name='changed'
        with self.assertRaisesRegex(ValueError,'CONTEXT_CHANGED'):check_bound(self.r)
        self.assertNotEqual(self.r.contract_store.bindings['C24']['status'],'PASS')

    def test_missing_rank_refuses_binding(self):
        self.capture();self.r.exchange=lambda row:[row]
        with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(self.r)
        self.assertNotEqual(self.r.contract_store.bindings['C24']['status'],'PASS')

    def test_different_rank_group_proof_refuses_binding(self):
        self.capture();self.r.exchange=lambda row:[row,dict(copy.deepcopy(row),rank=1,frames='different')]
        with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(self.r)
        self.assertNotEqual(self.r.contract_store.bindings['C24']['status'],'PASS')

    def test_different_backend_round_policy_refuses_binding(self):
        self.capture();self.r.exchange=lambda row:[row,dict(copy.deepcopy(row),rank=1,round_policy='different')]
        with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(self.r)
        self.assertNotEqual(self.r.contract_store.bindings['C24']['status'],'PASS')


if __name__=='__main__':unittest.main()
