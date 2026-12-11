"""Apply the reviewed new-image dense MLA reset field mapping."""
from pathlib import Path
import sys

root=Path(sys.argv[1])
p=root/'fault_injection/b3/mla_state_reset.py';s=p.read_text()
changes={
 'def verify_sources(runtime):':'def verify_sources(runtime,profile="026"):',
 'result.update(source_proof(runtime))':'result.update(source_proof(runtime,profile))',
 'def review_mla(owner,spec,cfg):':'def review_mla(owner,spec,cfg,profile="026"):',
 '    dense_layer(owner)':'    dense_layer(owner,profile)',
 '    require(spec.scale_dim==0':'    require(profile in ("026","030"),"P3_MLA_RESET_PROFILE")\n    if profile=="030":\n        require(spec.tokens_per_state==1 and spec.model_version is None\n                and not spec.cache_sparse_sfa_turboquant and not spec.cache_sparse_sfa_hif8\n                and not spec.indexes_kv_by_block_stride and spec.cache_role is None\n                and spec.num_heads==1 and spec.state_content_bytes is None\n                and getattr(spec.kv_quant_mode,"name",None)=="NONE",\n                "P3_MLA_NEW_CACHE_FEATURE_UNREVIEWED")\n        require(spec.kv_lora_rank==owner.kv_lora_rank and spec.qk_rope_head_dim==owner.qk_rope_head_dim,\n                "P3_MLA_NEW_SPEC_OWNER_GEOMETRY")\n    ratio=spec.compress_ratio if profile=="026" else spec.tokens_per_state\n    require(spec.scale_dim==0',
 'and spec.compress_ratio==1':'and ratio==1',
 'def prepare(runtime):':'def prepare(runtime,profile="026"):',
 'review_mla(context[name],item,cfg)':'review_mla(context[name],item,cfg,profile)',
 'def reset(runtime, payload):':'def reset(runtime, payload, *, profile="026"):',
 'sources = verify_sources(runtime)':'sources = verify_sources(runtime,profile)',
 'names, views = prepare(runtime)':'names, views = prepare(runtime,profile)',
}
for old,new in changes.items():
 assert s.count(old)==1,(str(p),old,s.count(old));s=s.replace(old,new)
p.write_text(s,encoding='utf-8',newline='\n')
p=root/'fault_injection/b3/state_reset_dispatch.py';s=p.read_text();old='    adapter=qsa_state_reset if qsa_owner else request_state_reset'
assert s.count(old)==1
s=s.replace(old,"""    if not qsa_owner and any((type(o).__module__,type(o).__name__)==
            ('vllm_ascend.attention.mla_v1','AscendMLAAttention') for o in context.values()):
        return mla_state_reset.reset(runtime,payload,profile='030')
"""+old)
p.write_text(s,encoding='utf-8',newline='\n')
test='''import unittest,sys
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.b3 import mla_state_reset as resetter,state_reset_dispatch as dispatch
from test_mla_reader_reset import payload
from test_mla_new_reader import new_fixture

def fixture():
    r,mods,o,args,metadata,layers=new_fixture()
    spec=r.runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec
    spec.tokens_per_state=1;spec.model_version=None;spec.cache_role=None
    spec.cache_sparse_sfa_turboquant=False;spec.cache_sparse_sfa_hif8=False
    spec.indexes_kv_by_block_stride=False;spec.num_heads=1;spec.state_content_bytes=None
    spec.kv_quant_mode=NS(name='NONE');spec.kv_lora_rank=o.kv_lora_rank;spec.qk_rope_head_dim=o.qk_rope_head_dim
    r.runner.kv_cache_config.kv_cache_groups=[NS(layer_names=['mla.attn'],kv_cache_specs={'mla.attn':spec})]
    return r,mods,o,spec

class Tests(unittest.TestCase):
    def test_new_owner_two_phase_all_workers_and_zero_proof(self):
        with torch.inference_mode():r,mods,o,spec=fixture()
        p=payload()
        with patch.dict(sys.modules,mods),patch.object(resetter,'verify_sources',return_value={'new':'sha'}) as sources:
            prep=dispatch.reset(r,p)
            self.assertTrue(all(t.count_nonzero()>0 for t in o.kv_cache))
            p.update(phase='commit',tokens={str(i):prep['token'] for i in r.group.members})
            done=dispatch.reset(r,p)
        sources.assert_called_with(r,'030')
        self.assertTrue(done['evidence']['all_views_zero_verified'])
        self.assertFalse(done['evidence']['old_snapshot_written'])
        self.assertTrue(all(t.count_nonzero()==0 for t in o.kv_cache))

    def test_new_features_missing_fields_and_identity_reject_without_writes(self):
        changes={'tokens_per_state':4,'model_version':'v4','cache_role':'indexer',
                 'cache_sparse_sfa_turboquant':True,'cache_sparse_sfa_hif8':True,
                 'indexes_kv_by_block_stride':True,'num_heads':2,'state_content_bytes':64,
                 'kv_quant_mode':NS(name='INT8'),'kv_lora_rank':16,'qk_rope_head_dim':8}
        for key,value in changes.items():
            with self.subTest(key=key):
                r,mods,o,spec=fixture();setattr(spec,key,value)
                with patch.dict(sys.modules,mods),self.assertRaises(ValueError):resetter.prepare(r,'030')
                self.assertTrue(all(t.count_nonzero()>0 for t in o.kv_cache))
        r,mods,o,spec=fixture();del spec.tokens_per_state
        with patch.dict(sys.modules,mods),self.assertRaises(AttributeError):resetter.prepare(r,'030')
        self.assertTrue(all(t.count_nonzero()>0 for t in o.kv_cache))

    def test_unknown_owner_or_profile_cannot_use_new_adapter(self):
        r,mods,o,spec=fixture()
        with patch.dict(sys.modules,mods):
            with self.assertRaises(ValueError):resetter.prepare(r,'026')
            with self.assertRaises(ValueError):resetter.prepare(r,'unknown')
        self.assertTrue(all(t.count_nonzero()>0 for t in o.kv_cache))

    def test_new_sources_are_required(self):
        r,mods,o,spec=fixture()
        with patch.object(resetter,'base_sources',return_value={'base':'sha'}),patch.object(resetter,'source_proof',return_value={'new':'sha'}) as check:
            self.assertEqual(resetter.verify_sources(r,'030'),{'base':'sha','new':'sha'})
            check.assert_called_once_with(r,'030')
        with patch.object(resetter,'base_sources',return_value={}),patch.object(resetter,'source_proof',side_effect=ValueError('source')):
            with self.assertRaises(ValueError):resetter.reset(r,payload(),profile='030')
        self.assertTrue(all(t.count_nonzero()>0 for t in o.kv_cache))

if __name__=='__main__':unittest.main()
'''
(root/'experiments/v11_20261206/test_mla_new_reset.py').write_text(test,encoding='utf-8',newline='\n')
