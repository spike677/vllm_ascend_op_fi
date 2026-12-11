import copy
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.b3 import qsa_state_reset as qsa, state_reset_dispatch as dispatch
from test_request_state_reset import runtime


def fixture():
    r=runtime()
    r.runner.vllm_config.parallel_config=NS(prefill_context_parallel_size=1,decode_context_parallel_size=1)
    modules={}
    for mod,name in list(qsa.QSA_SPECS)+list(qsa.QSA_OWNERS.values()):
        modules.setdefault(mod,NS())
        setattr(modules[mod],name,type(name,(),{'__module__':mod}))
    for suffix,spec_name in [('raw','CircularBufferSpec'),('compressed','MLAAttentionSpec')]:
        smod=next(m for m,n in qsa.QSA_SPECS if n==spec_name)
        spec=getattr(modules[smod],spec_name)()
        ratio=4
        spec.block_size=4 if suffix=='raw' else 16
        spec.tokens_per_state=1 if suffix=='raw' else ratio
        spec.num_kv_heads=1;spec.head_size=8;spec.head_size_v=0;spec.dtype=torch.bfloat16
        spec.cache_role=NS(name='INDEXER')
        mod,name=qsa.QSA_OWNERS[spec_name]
        owner=getattr(modules[mod],name)()
        owner.kv_cache=torch.ones(2,4,1,8,dtype=torch.bfloat16)
        owner.head_size=8;owner.dtype=torch.bfloat16;owner.compress_ratio=4
        owner.cache_config=NS(block_size=16)
        owner.key_head_size=8;owner.cache_rope_positions=False
        r.runner.compilation_config.static_forward_context[suffix]=owner
        r.runner.kv_caches.append(owner.kv_cache)
        r.runner.kv_cache_config.kv_cache_groups.append(NS(layer_names=[suffix],kv_cache_specs={suffix:spec}))
    return r,modules


def payload():
    return dict(phase='prepare',prefix_reset_confirmed=True,boot_ids={str(r):'boot'+str(r) for r in (2,4,6,8)})


class QSAResetTests(unittest.TestCase):
    def test_prepare_is_readonly_commit_zeroes_all_views_not_parameters(self):
        with torch.inference_mode():r,modules=fixture()
        weight=r.model.weight.clone();p=payload()
        with patch.dict(sys.modules,modules),patch.object(qsa,'verify_sources',return_value={'fixture':'reviewed'}):
            prep=dispatch.reset(r,p)
            self.assertEqual(prep['layers'],['state','raw','compressed'])
            self.assertTrue(all(t.count_nonzero()>0 for t in qsa.flatten(r.runner.kv_caches)))
            p.update(phase='commit',tokens={str(i):prep['token'] for i in r.group.members})
            done=dispatch.reset(r,p)
        self.assertTrue(done['evidence']['all_views_zero_verified'])
        self.assertFalse(done['evidence']['old_snapshot_written'])
        self.assertTrue(torch.equal(weight,r.model.weight))
        self.assertTrue(all(t.count_nonzero()==0 for t in qsa.flatten(r.runner.kv_caches)))

    def test_exact_mrope_position_bytes_zeroed(self):
        r,modules=fixture();o=r.runner.compilation_config.static_forward_context['raw']
        spec=r.runner.kv_cache_config.kv_cache_groups[1].kv_cache_specs['raw']
        o.cache_rope_positions=True;o.rope_position_offset=8;o.head_size=spec.head_size=20
        o.kv_cache=torch.ones(2,4,1,20,dtype=torch.bfloat16)
        r.runner.kv_caches[1]=o.kv_cache;p=payload()
        with patch.dict(sys.modules,modules),patch.object(qsa,'verify_sources',return_value={}):
            prep=qsa.reset(r,p);p.update(phase='commit',tokens={str(i):prep['token'] for i in r.group.members})
            qsa.reset(r,p)
        self.assertEqual(o.kv_cache[...,8:].view(torch.int64).count_nonzero(),0)

    def test_unreviewed_owners_shapes_features_and_pool_reject_before_writes(self):
        for case in ('foreign_owner','foreign_spec','cp','speculative','ratio','ring','fp8','role','shape','alias','pool','mrope'):
            with self.subTest(case=case):
                r,modules=fixture();ctx=r.runner.compilation_config.static_forward_context
                o=ctx['raw'];s=r.runner.kv_cache_config.kv_cache_groups[1].kv_cache_specs['raw']
                if case=='foreign_owner':o.__class__=type(type(o).__name__,(),{'__module__':'foreign'})
                if case=='foreign_spec':s.__class__=type(type(s).__name__,(),{'__module__':type(s).__module__})
                if case=='cp':r.runner.vllm_config.parallel_config.prefill_context_parallel_size=2
                if case=='speculative':r.runner.vllm_config.speculative_config=NS()
                if case=='ratio':o.compress_ratio=3
                if case=='ring':s.block_size=8
                if case=='fp8':o.dtype=torch.float32
                if case=='role':r.runner.kv_cache_config.kv_cache_groups[2].kv_cache_specs['compressed'].cache_role=NS(name='MAIN')
                if case=='shape':o.kv_cache=o.kv_cache.transpose(1,2)
                if case=='alias':r.runner.kv_caches[0][0]=r.model.weight
                if case=='pool':r.runner.kv_caches.append(torch.ones(2))
                if case=='mrope':o.cache_rope_positions=True;o.rope_position_offset=8
                with patch.dict(sys.modules,modules),self.assertRaises(ValueError):qsa.prepare(r)
                self.assertTrue(all(t.count_nonzero()>0 for t in qsa.flatten(r.runner.kv_caches)))

    def test_changed_view_and_missing_rank_tokens_do_not_commit(self):
        r,modules=fixture();p=payload()
        with patch.dict(sys.modules,modules),patch.object(qsa,'verify_sources',return_value={}):
            prep=qsa.reset(r,p)
            p.update(phase='commit',tokens={'2':prep['token']})
            with self.assertRaisesRegex(ValueError,'ALL_PREPARES'):qsa.reset(r,p)
            p['tokens']={str(i):prep['token'] for i in r.group.members}
            o=r.runner.compilation_config.static_forward_context['raw'];o.kv_cache=o.kv_cache.clone()
            r.runner.kv_caches[1]=o.kv_cache
            with self.assertRaisesRegex(ValueError,'PREPARE_CHANGED'):qsa.reset(r,p)
        self.assertTrue(o.kv_cache.count_nonzero()>0)

    def test_source_change_cannot_be_accepted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            from pathlib import Path
            f=Path(td)/'changed.py';f.write_text('changed')
            runner_cls=type('Runner',(),{'__module__':'vllm_ascend.worker.v2.model_runner'})
            r=NS(runner=runner_cls())
            mod=next(iter(qsa.QSA_SOURCES))
            with patch.object(qsa,'base_sources',return_value={}),patch.dict(sys.modules,{mod:NS(__file__=str(f))}):
                with self.assertRaisesRegex(ValueError,'SOURCE_CHANGED'):qsa.verify_sources(r)

    def test_unknown_or_old_cache_uses_original_adapter(self):
        r=runtime()
        with patch.object(dispatch, 'reset', wraps=dispatch.reset):
            with patch('fault_injection.b3.request_state_reset.reset',return_value={'old':True}) as old:
                self.assertEqual(dispatch.reset(r,{}),{'old':True});old.assert_called_once_with(r,{})


if __name__=='__main__':unittest.main()
