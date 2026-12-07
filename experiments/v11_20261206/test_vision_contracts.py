import copy
import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.vision_contracts import VisionContracts,definitions,review,bind,check_bound
from fault_injection.b3.foundation_binding import ZERO
from test_contract_topology import fixture

class Patch(torch.nn.Conv3d):
    def __init__(self):
        super().__init__(3,2,(2,16,16),stride=(2,16,16));self.eval();self._forward_method=self.forward_oot
    def _forward_conv(self,x):return super().forward(x)
    def forward_oot(self,x):return self._forward_conv(x)
    def forward(self,x):return self._forward_method(x)

def runtime():
    module=Patch();store=fixture(2);store.observe_failure('C10','NOT_OBSERVED');store.roles.pop('vision.patch_conv3d',None)
    r=types.SimpleNamespace(model=module,runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['image'],req_id_to_index={'image':0})),
        rank=0,boot_id=store.boot_id,owner=None,in_step=False,modules={'patch':module},contract_store=store,
        group=types.SimpleNamespace(members=(0,1)),target_cache={n:[('patch',module)] for n in definitions()},
        audit=lambda:dict(recovery_required=False,**{k:0 for k in ZERO}))
    for key in ('module_contracts','quant_contracts','parameter_contracts','logits_contracts'):setattr(r,key,types.SimpleNamespace(observer=None))
    r.vision_contracts=VisionContracts(r)
    r.exchange=lambda row:[row,dict(copy.deepcopy(row),rank=1)]
    return r

class VisionContractsTests(unittest.TestCase):
    def setUp(self):
        p=patch('fault_injection.b3.vision_contracts.current');p.start();self.addCleanup(p.stop)
    def capture(self,r):
        p=r.vision_contracts;p.begin('baseline')
        with p.scope(types.SimpleNamespace(num_scheduled_tokens={'image':10})):
            result=r.model(torch.ones(4,3,2,16,16));result=result.flatten(2).transpose(1,2)+1
        report=p.stop();return review(report)
    def test_actual_capture_binding_preserves_text_proofs_and_role_invalidation(self):
        r=runtime();old=copy.deepcopy(r.contract_store.bindings['C01']['sites']);self.capture(r);bind(r)
        self.assertEqual(r.contract_store.bindings['C10']['status'],'PASS')
        self.assertTrue(all(site in r.contract_store.bindings['C01']['sites'] for site in old))
        self.assertIn('vision.patch_conv3d',r.contract_store.roles)
        r.model._forward_method=lambda x:x
        with self.assertRaises(ValueError):check_bound(r)
        self.assertEqual(r.contract_store.bindings['C10']['status'],'UNKNOWN')
        self.assertEqual(r.contract_store.bindings['C01']['status'],'PASS')
        self.assertNotIn('vision.patch_conv3d',r.contract_store.roles)
    def test_missing_peer_never_records_visual_binding(self):
        r=runtime();self.capture(r);r.exchange=lambda row:[row]
        with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(r)
        self.assertNotEqual(r.contract_store.bindings['C10']['status'],'PASS')
    def test_wrong_actual_forward_refuses_before_capture(self):
        r=runtime();r.model._forward_method=lambda x:x
        with self.assertRaisesRegex(ValueError,'FORWARD_OOT'):r.vision_contracts.begin('baseline')
        self.assertIsNone(r.vision_contracts.observer)
