import copy
import types
import unittest
from unittest.mock import patch
import torch
from test_rope_contract_observer import OP
from test_contract_topology import fixture
from fault_injection.b3.rope_contracts import RopeContracts,definitions,review,bind,check_bound,validate_parent
from fault_injection.b3.foundation_binding import ZERO
from fault_injection.b3 import rope_contract_observer as observer,rope_contract_join as join

class Parent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rotary_emb=types.SimpleNamespace(cos_sin_cache=torch.randn(8192,2),mrope_section=[1,0,0],mrope_interleaved=True,rotary_dim=2)
        self.num_heads=2;self.num_kv_heads=1;self.head_dim=2;self.config=types.SimpleNamespace(rms_norm_eps=1e-5,model_type='qwen3_5');self.attn_output_gate=True
    def forward(self,positions,hidden):
        return OP(hidden,torch.ones(2),torch.ones(2),self.rotary_emb.cos_sin_cache[positions],2,1,2,1e-5,[1,0,0],True,2,has_gate=True)[0]


def runtime():
    module=Parent();store=fixture(2);store.observe_failure('C13','NOT_OBSERVED');store.observe_failure('C14','NOT_OBSERVED');store.roles.pop('attention.rope',None)
    r=types.SimpleNamespace(model=module,model_device=torch.device('cpu'),runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p'],req_id_to_index={'p':0})),
        rank=0,boot_id=store.boot_id,owner=None,in_step=False,modules={'a':module,'a.rotary_emb':module.rotary_emb},contract_store=store,
        group=types.SimpleNamespace(members=(0,1)),target_cache={n:[('a.rotary_emb',module.rotary_emb)] for n in definitions()},
        audit=lambda:dict(recovery_required=False,**{k:0 for k in ZERO}))
    for key in ('module_contracts','quant_contracts','parameter_contracts','logits_contracts','vision_contracts'):setattr(r,key,types.SimpleNamespace(observer=None))
    r.rope_contracts=RopeContracts(r);r.exchange=lambda row:[row,dict(copy.deepcopy(row),rank=1)]
    return r

class RopeContractsTests(unittest.TestCase):
    def setUp(self):
        for target,value in (('fault_injection.b3.rope_contracts.current',None),('fault_injection.b3.rope_contract_observer.SCHEMAS',(str(OP._schema),)),('fault_injection.b3.rope_contract_join.FUSED',str(OP._schema))):
            p=patch(target) if value is None else patch(target,value);p.start();self.addCleanup(p.stop)
    def capture(self,r):
        p=r.rope_contracts;p.begin('baseline')
        with p.scope(types.SimpleNamespace(num_scheduled_tokens={'p':3})):r.model(torch.tensor([3,4,5]).expand(3,-1),torch.ones(3,12))
        return review(p.stop())
    def test_bind_only_actual_fused_branch_and_invalidate_cache(self):
        r=runtime();self.capture(r);bind(r)
        self.assertEqual(r.contract_store.bindings['C13']['status'],'PASS')
        self.assertEqual(r.contract_store.bindings['C14']['status'],'UNKNOWN')
        self.assertIn('attention.rope',r.contract_store.roles)
        r.model.rotary_emb.cos_sin_cache=r.model.rotary_emb.cos_sin_cache.clone()
        with self.assertRaisesRegex(ValueError,'CACHE_OR_GEOMETRY_CHANGED'):check_bound(r)
        self.assertNotIn('attention.rope',r.contract_store.roles)
    def test_missing_rank_or_divergent_options_never_bind(self):
        for mode in ('missing','options'):
            r=runtime();self.capture(r)
            r.exchange=(lambda row:[row]) if mode=='missing' else (lambda row:[row,dict(copy.deepcopy(row),rank=1,frames='different')])
            with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(r)
            self.assertEqual(r.contract_store.bindings['C13']['status'],'UNKNOWN')
    def test_wrong_geometry_invalidates_before_binding(self):
        r=runtime();self.capture(r);r.model.head_dim=99
        with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(r)
        self.assertNotEqual(r.contract_store.bindings['C13']['status'],'PASS')

    def test_owned_dispatcher_uses_original_source_and_refuses_foreign(self):
        r=runtime();module=r.model;original=module.forward
        def wrapper(*args,_module=module,_original=original,**kwargs):return _original(*args,**kwargs)
        module.forward=wrapper;r.permanent_bindings=[(module,'forward',wrapper)]
        r.model_device=types.SimpleNamespace(type='npu')
        with patch('fault_injection.b3.rope_contracts.source_matches',return_value=True) as check:
            found=validate_parent(r,module)
            self.assertIs(found.__self__,module);self.assertIs(found.__func__,Parent.forward)
            import inspect
            check.assert_called_once_with(r,'rope.attention',inspect.getsourcefile(Parent.forward))
        r.permanent_bindings=[]
        with self.assertRaisesRegex(ValueError,'FOREIGN_FORWARD'):validate_parent(r,module)
        r.permanent_bindings=[(module,'forward',wrapper)]
        wrapper.__kwdefaults__['_original']=Parent().forward
        with self.assertRaisesRegex(ValueError,'OWNED_ORIGINAL'):validate_parent(r,module)

if __name__=='__main__':unittest.main()
