import unittest
from types import SimpleNamespace as NS,FunctionType
from unittest.mock import patch
import torch
from test_qwen_dense_protocol import fixture as dense_fixture
from fault_injection.b3.qwen_attention_protocol import check,targets
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.recipes import recipe


def fixture(profile='026'):
    reg,d,r,_=dense_fixture(profile)
    d.config.layer_types=[l.layer_type for l in d.layers]
    def forward(self,*args,**kwargs):pass
    forward.__module__='vllm_ascend.patch.worker.patch_qwen3_5';forward.__qualname__='AscendQwen3NextAttention.forward'
    cls=type('Qwen3NextAttention',(),{'forward':forward})
    p=cls();p.config=d.config;p.attn_output_gate=True
    p.rotary_emb=NS(mrope_section=[1,1,2],cos_sin_cache=torch.zeros(8,8))
    d.layers[0].self_attn=p
    model=NS(language_model=NS(model=d),named_modules=lambda:[('decoder.layers.0.self_attn',p)])
    reg.model=model;reg.runner=r
    return reg,d,r,p


class Tests(unittest.TestCase):
    def test_two_images_only_full_attention(self):
        for profile in ('026','qwen4'):
            reg,d,r,p=fixture(profile)
            self.assertEqual(check(reg,d,r),[p])
            targets(reg,{},[('decoder.layers.0.self_attn.rotary_emb',p.rotary_emb)])

    def test_shared_rotary_with_distinct_parents_is_valid(self):
        reg,d,r,p=fixture();second=type(p)();second.__dict__.update(p.__dict__)
        layer=d.layers[1];layer.layer_type='full_attention';layer.self_attn=second;d.config.layer_types[1]='full_attention'
        self.assertEqual(check(reg,d,r),[p,second])
        reg.model.named_modules=lambda:[('a',p),('b',second)]
        targets(reg,{},[('a.rotary_emb',p.rotary_emb),('b.rotary_emb',p.rotary_emb)])

    def test_branch_and_parent_identity_negatives(self):
        for case in ('kind','missing','config','section','shape','gate','binding'):
            with self.subTest(case=case):
                reg,d,r,p=fixture()
                if case=='kind':d.config.layer_types=['linear_attention','linear_attention']
                if case=='missing':d.layers[0].self_attn=None
                if case=='config':p.config=NS(model_type='qwen3_next')
                if case=='section':del p.rotary_emb.mrope_section
                if case=='shape':p.rotary_emb.cos_sin_cache=torch.zeros(8,7)
                if case=='gate':p.attn_output_gate=None
                if case=='binding':p.forward=lambda *a:None
                with self.assertRaises(ValueError):check(reg,d,r)

    def test_target_set_and_rotary_object_negatives(self):
        reg,d,r,p=fixture()
        for pairs in ([],[('foreign.rotary_emb',p.rotary_emb)],[('decoder.layers.0.self_attn.rotary_emb',object())],
                      [('decoder.layers.0.self_attn.rotary_emb',p.rotary_emb)]*2):
            with self.assertRaises(ValueError):targets(reg,{},pairs)

    def test_kv_excludes_gdn_and_checks_live_branch(self):
        from fault_injection.b3.qwen_attention_protocol import check_kv
        def setup():
            reg,d,r,p=fixture()
            attrs={'__module__':'vllm_ascend.attention.attention_v1'}
            for name in ('forward','reshape_and_cache','do_kv_cache_update'):
                def fn(self,*args,**kwargs):pass
                fn.__module__=attrs['__module__'];fn.__qualname__='AscendAttentionBackendImpl.'+name;attrs[name]=fn
            impl=type('AscendAttentionBackendImpl',(),attrs)()
            impl.vllm_config=r.vllm_config;r.vllm_config.cache_config=NS(enable_prefix_caching=False)
            r.vllm_config.kv_transfer_config=None;impl.attn_type='decoder';p.attn=NS(impl=impl)
            return reg,d,r,p,impl
        reg,d,r,p,impl=setup()
        self.assertEqual(check_kv(reg,d,r),[p])
        reg.model.named_modules=lambda:[('parent',p)]
        targets(reg,{'scope':'attention.new_key_all_layers'},[('parent.attn',p.attn)])
        with patch('fault_injection.b3.native_kv_protocol.check') as native:
            check_kv(reg,d,r,native=True);self.assertEqual(native.call_args.args[1].layers,[d.layers[0]])
        for case in ('prefix','external','sink','window','shared','binding'):
            reg,d,r,p,impl=setup()
            if case=='prefix':r.vllm_config.cache_config.enable_prefix_caching=True
            if case=='external':r.vllm_config.kv_transfer_config=object()
            if case=='sink':impl.sinks=object()
            if case=='window':impl.sliding_window=128
            if case=='shared':impl.kv_sharing_target_layer_name='other'
            if case=='binding':impl.do_kv_cache_update=lambda *a:None
            with self.subTest(case=case),self.assertRaises(ValueError):check_kv(reg,d,r)

    def test_output_layer_exclusions_preserve_dense_layer_and_strict_kv_cohort(self):
        from fault_injection.b3.qwen_attention_protocol import check_kv,check_output,output_selection
        for profile in ('026','qwen4'):
            reg,d,r,p=fixture(profile)
            attrs={'__module__':'vllm_ascend.attention.attention_v1'}
            for name in ('forward','reshape_and_cache','do_kv_cache_update'):
                def fn(self,*args,**kwargs):pass
                fn.__module__=attrs['__module__'];fn.__qualname__='AscendAttentionBackendImpl.'+name;attrs[name]=fn
            cls=type('AscendAttentionBackendImpl',(),attrs)
            a=cls();b=cls();a.vllm_config=b.vllm_config=r.vllm_config
            a.attn_type=b.attn_type='decoder';r.vllm_config.cache_config=NS(enable_prefix_caching=False)
            r.vllm_config.kv_transfer_config=None
            p.attn=NS(impl=a);other=type(p)();other.__dict__.update(p.__dict__);other.attn=NS(impl=b)
            d.layers[1].layer_type='full_attention';d.layers[1].self_attn=other;d.config.layer_types[1]='full_attention'
            reg.model.named_modules=lambda:[('a',p),('b',other)]
            b.sliding_window=128
            self.assertEqual(check_output(reg,d,r),[p])
            selected=output_selection(reg)
            self.assertEqual(selected['allowed'],{id(p.attn)})
            self.assertEqual(selected['excluded'],{id(other.attn)})
            self.assertIn('WINDOW',selected['reason_by_id'][id(other.attn)])
            targets(reg,{'scope':'attention.full_attention_backend'},[('a.attn',p.attn)])
            with self.assertRaisesRegex(ValueError,'TARGET_SET_CHANGED'):
                targets(reg,{'scope':'attention.full_attention_backend'},[('a.attn',p.attn),('b.attn',other.attn)])
            with self.assertRaisesRegex(ValueError,'WINDOW_OR_SINK'):check_kv(reg,d,r)
            b.sliding_window=None;b.sinks=object()
            self.assertIn('SINK',output_selection(reg)['reason_by_id'][id(other.attn)])
            b.kv_sharing_target_layer_name='a'
            with self.assertRaisesRegex(ValueError,'SHARED_CACHE'):check_output(reg,d,r)
            b.kv_sharing_target_layer_name=None;b.do_kv_cache_update=lambda *args:None
            with self.assertRaisesRegex(ValueError,'CALLABLE_CHANGED'):check_output(reg,d,r)
            del b.do_kv_cache_update;a.sliding_window=128
            with self.assertRaisesRegex(ValueError,'NO_REVIEWED_LAYER'):check_output(reg,d,r)

    def test_all_kv_variants_keep_exact_names_and_native_branch(self):
        for image,rules in REGISTRY['images'].items():
            clsname='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if rules['profile']=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration'
            module,name=clsname.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS())
            reg=ComponentRegistry(image,model=model,runner=NS());decl=rules['model_role_wiring'][clsname]['attention.new_key_all_layers']
            ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
            with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.qwen_attention_protocol.check_kv') as guard,patch('fault_injection.b3.qwen_attention_protocol.targets'):
                for name in decl['reviewed_internal_names']:
                    got=reg.preflight(recipe(name)[0],[('parent.attn',object())])
                    self.assertTrue(got['eligible_for_role_trial']);self.assertEqual(guard.call_args.kwargs['native'],name=='b3.row41.kv_tail_corruption')
                self.assertEqual(len(decl['reviewed_internal_names']),17)
                d=recipe('b3.row14.key_integer_quant.token_post')[0];d=dict(d,name='unknown.kv')
                with self.assertRaisesRegex(ValueError,'VARIANT_COMPOSITION'):reg.preflight(d,[('parent.attn',object())])

    def test_native_attention_actual_geometry_and_parent_agreement(self):
        from fault_injection.b3.qwen_attention_protocol import check_output
        reg,d,r,p=fixture();p.num_heads=12;p.head_dim=256
        d.layers[0].post_attention_layernorm=NS(weight=torch.ones(5120,dtype=torch.bfloat16))
        p.attn=NS(impl=NS(num_heads=12,head_size=256))
        with patch('fault_injection.b3.qwen_attention_protocol.check_kv',return_value=[p]),patch('fault_injection.b3.native.configuration') as native:
            check_output(reg,d,r,native=True);native.assert_called_once()
            p.num_heads=6
            with self.assertRaisesRegex(ValueError,'ACTUAL_PARENT_GEOMETRY'):check_output(reg,d,r,native=True)
            p.num_heads=12;d.layers[0].post_attention_layernorm.weight=torch.ones(4096,dtype=torch.bfloat16)
            check_output(reg,d,r,native=True)
            p.num_heads=6;p.attn.impl.num_heads=6;check_output(reg,d,r,native=True)
            d.layers[0].post_attention_layernorm.weight=torch.ones(1024,dtype=torch.bfloat16)
            with self.assertRaisesRegex(ValueError,'PREFIX_WIDTH'):check_output(reg,d,r,native=True)
            check_output(reg,d,r,native=False)

    def test_attention_output_three_named_gates(self):
        for image,rules in REGISTRY['images'].items():
            clsname='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if rules['profile']=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration'
            module,name=clsname.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS())
            reg=ComponentRegistry(image,model=model,runner=NS());decl=rules['model_role_wiring'][clsname]['attention.full_attention_backend']
            ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
            with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.qwen_attention_protocol.check_output') as guard,patch('fault_injection.b3.qwen_attention_protocol.targets'):
                for name in decl['reviewed_internal_names']:
                    got=reg.preflight(recipe(name)[0],[('parent.attn',object())]);self.assertTrue(got['eligible_for_role_trial'])
                    self.assertEqual(guard.call_args.kwargs['native'],name=='b3.row26.attention_destination')
                self.assertEqual(len(decl['reviewed_internal_names']),3)

    def test_named_gate_retains_shared_rotary_parent_semantics(self):
        for image,rules in REGISTRY['images'].items():
            clsname='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration' if rules['profile']=='026' else 'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration'
            module,name=clsname.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS())
            rotary=object();parent=NS(rotary_emb=rotary);model.named_modules=lambda:[('parent',parent)]
            reg=ComponentRegistry(image,model=model,runner=NS());decl=rules['model_role_wiring'][clsname]['attention.rope']
            ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
            with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.qwen_attention_protocol.check') as guard,patch('fault_injection.b3.qwen_attention_protocol.targets') as target:
                for name in decl['reviewed_internal_names']:
                    got=reg.preflight(recipe(name)[0],[('parent.rotary_emb',rotary)])
                    self.assertTrue(got['eligible_for_role_trial']);guard.assert_called();target.assert_called()
                self.assertEqual(len(decl['reviewed_internal_names']),2)


if __name__=='__main__':unittest.main()
