"""M2 semantic selection, source identity and non-authorizing binding tests."""
import copy
import hashlib
import inspect
from pathlib import Path
import types
import unittest
from fault_injection.b3.component_registry import ComponentRegistry, qualified
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.model_roles import SemanticTargets
from test_model_roles import model_fixture


class ReviewedNorm:
    def forward(self, x):
        return x

class ReviewedSampler:
    def __call__(self,x):raise AssertionError('binding must not sample')
    def sample(self,x):raise AssertionError('binding must not sample')


def fixture(cls=ReviewedNorm):
    path=Path(inspect.getsourcefile(cls))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    role=dict(selector=('layers',('input_layernorm',)),
              implementations={qualified(cls):dict(sha256=digest)},
              protocols=[dict(component='Norm.residual_branches')],
              binding_phase='after_load',qualification='UNVERIFIED_BINDING')
    data=dict(input_sha256={},images={'cpu-fixture':dict(sources={path.name:digest},roles={'norm':role})})
    return ComponentRegistry('cpu-fixture',registry=data)


class RegistryTests(unittest.TestCase):
    def test_compiled_protocols_preserve_evidence_and_no_qualification(self):
        self.assertEqual(len(REGISTRY['images']),2)
        self.assertEqual(sum(len(v['protocols']) for v in REGISTRY['images'].values()),27)
        for image in REGISTRY['images'].values():
            self.assertEqual(len(image['roles']),18)
            for rule in image['roles'].values():
                self.assertFalse(rule['qualification_granted'])
                if rule['role']=='tp.collective_buffers':self.assertIsNone(rule['selector'])
                else:self.assertTrue(rule['selector'])
                for protocol in rule['protocols']:
                    for field in ('boundary','conditions','returns','producer','consumers','recovery','source_evidence'):
                        self.assertTrue(protocol[field],field)

    def test_qwen_head_proof_does_not_bless_other_roles(self):
        for image in REGISTRY['images'].values():
            models=image['model_role_wiring']
            names=['vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration'] if image['profile']=='026' else ['vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration','vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration']
            for name in names:
                head=models[name]['decoder.lm_head'];norm=models[name]['decoder.input_and_post_attention_norm']
                self.assertEqual(head['runtime_requirements'],['qwen_wrapped_standard_head'])
                self.assertIn('source_review_sha256',head)
                self.assertIsNot(head,norm)
                self.assertNotIn('qwen_wrapped_standard_head',norm['runtime_requirements'])
                self.assertEqual(set(head['reviewed_internal_names']),{'b3.row12.vocabulary_collapse','b3.row19.accumulation_precision'})

    def test_bind_actual_object_without_executing_forward(self):
        result=fixture().bind('norm',ReviewedNorm())
        self.assertEqual(result['type'],qualified(ReviewedNorm))
        self.assertFalse(result['qualification_granted'])
        self.assertEqual(result['protocols'],['Norm.residual_branches'])

    def test_old_image_uses_imported_mlp_and_sampler_base_source(self):
        old = next(v for v in REGISTRY['images'].values() if v['profile'] == '026')
        new = next(v for v in REGISTRY['images'].values() if v['profile'] == 'qwen4')
        self.assertIn('vllm.model_executor.models.qwen2_moe.Qwen2MoeMLP',
                      old['roles']['decoder.generic_activation']['implementations'])
        self.assertIn('vllm/v1/sample/sampler.py', old['sources'])
        self.assertIn('vllm.model_executor.models.qwen3_moe.Qwen3MoeMLP',
                      new['roles']['decoder.generic_activation']['implementations'])

    def test_reviewed_sampler_binds_call_and_sample_without_module_forward(self):
        r=fixture(ReviewedSampler)
        r.rules['roles']['norm']['implementations'][qualified(ReviewedSampler)]['callable_attributes']=('__call__','sample')
        obj=ReviewedSampler()
        result=r.bind('norm',obj)
        self.assertEqual(set(result['callables']),{'__call__','sample'})
        obj.sample=lambda x:x
        with self.assertRaisesRegex(ValueError,'BINDING_CHANGED'):
            r.bind('norm',obj)

    def test_unknown_image_role_and_same_named_foreign_class_refused(self):
        with self.assertRaisesRegex(ValueError,'STACK_ADAPTER'):
            ComponentRegistry('unknown').role('norm')
        with self.assertRaisesRegex(ValueError,'ROLE_ADAPTER'):
            fixture().role('unknown')
        alien=type('ReviewedNorm',(),{'__module__':'foreign_plugin'})()
        with self.assertRaisesRegex(ValueError,'CLASS_ADAPTER'):
            fixture().bind('norm',alien)

    def test_changed_source_refused(self):
        r=fixture();r.rules['roles']['norm']['implementations'][qualified(ReviewedNorm)]['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'IMPLEMENTATION_UNREVIEWED'):
            r.bind('norm',ReviewedNorm())

    def test_first_role_resolution_preserves_role_after_model_identity_check(self):
        r=fixture();r.model=ReviewedNorm()
        ref=dict(path=Path(__file__).name,sha256=next(iter(r.rules['sources'].values())))
        r.rules['model_role_wiring']={qualified(ReviewedNorm):{'norm':dict(source_evidence=[ref])}}
        self.assertEqual(r.role('norm')['protocols'][0]['component'],'Norm.residual_branches')
        self.assertTrue(r.model_checked)
        r.rules['roles']['new_role']=r.rules['roles']['norm']
        with self.assertRaisesRegex(ValueError,'ROLE_COMPOSITION_REVIEW_REQUIRED:new_role'):
            r.role('new_role')
        self.assertEqual(r.role('norm')['protocols'][0]['component'],'Norm.residual_branches')
        self.assertEqual(r.bind('norm',ReviewedNorm())['role'],'norm')

    def test_instance_wrapper_and_wrong_self_refused(self):
        obj=ReviewedNorm()
        obj.forward=lambda x:x
        with self.assertRaisesRegex(ValueError,'BINDING_CHANGED'):
            fixture().bind('norm',obj)
        obj.forward=ReviewedNorm().forward
        with self.assertRaisesRegex(ValueError,'BINDING_CHANGED'):
            fixture().bind('norm',obj)

    def test_runtime_binder_uses_static_selector_and_deduplicates_aliases(self):
        model,runner=model_fixture();layer=model.language_model.model.layers[0]
        layer.post_attention_layernorm=layer.input_layernorm
        calls=[]
        class Rules:
            def role(self,role):
                return dict(selector=('layers',('input_layernorm','post_attention_layernorm')))
            def bind(self,role,obj):
                calls.append(obj)
                return dict(source_review='M1_SOURCE_RULE_BOUND')
        resolver=SemanticTargets(model,runner=runner,registry=Rules())
        pairs=resolver.resolve('decoder.input_and_post_attention_norm')
        self.assertEqual(len({id(obj) for _,obj in pairs}),len(pairs))
        self.assertTrue(all(row['source_review']=='M1_SOURCE_RULE_BOUND'
                            for row in resolver.binding_reports['decoder.input_and_post_attention_norm']))

    def test_structural_observation_cannot_replace_static_missing_slot(self):
        model,runner=model_fixture();layer=model.language_model.model.layers[0]
        layer.renamed=layer.input_layernorm;del layer.input_layernorm
        class Rules:
            def role(self,role):return dict(selector=('layers',('input_layernorm',)))
            def bind(self,role,obj):return dict(source_review='M1_SOURCE_RULE_BOUND')
        resolver=SemanticTargets(model,runner=runner,registry=Rules())
        pairs=resolver.resolve('decoder.input_and_post_attention_norm')
        self.assertNotIn(id(layer.renamed),[id(obj) for _,obj in pairs])


if __name__=='__main__':unittest.main()
