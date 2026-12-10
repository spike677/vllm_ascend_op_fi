import unittest
from p3_static_registry import upstream_registry, ascend_overrides, patch_declarations


class StaticRegistryTests(unittest.TestCase):
    def test_merge_precedence_and_absolute_module(self):
        text = "A={'X':('old','X')}\nB={'X':('vllm.models.new','New'),'Y':('y','Y')}\n_VLLM_MODELS={**A,**B}"
        self.assertEqual(upstream_registry(text), {'X':'vllm.models.new:New','Y':'vllm.model_executor.models.y:Y'})

    def test_dynamic_expression_is_not_executed_or_guessed(self):
        with self.assertRaisesRegex(ValueError, 'REGISTRY_UNRESOLVED'):
            upstream_registry('_VLLM_MODELS = build_models()')
        rows, gaps = ascend_overrides('def register_model():\n ModelRegistry.register_model(name, compute())')
        self.assertFalse(rows)
        self.assertEqual(len(gaps), 1)

    def test_literal_embedding_alias_comprehension(self):
        text="A={'X':('x','X'),'Y':('y','Y')}\nB={k:(mod,cls) for k,(mod,cls) in A.items() if cls=='X'}\n_VLLM_MODELS={**B}"
        self.assertEqual(upstream_registry(text), {'X':'vllm.model_executor.models.x:X'})

    def test_conditional_registration_preserves_condition(self):
        rows, gaps = ascend_overrides("def register_model():\n if enabled:\n  ModelRegistry.register_model('X','pkg:New')")
        self.assertEqual(rows[0]['conditions'], ['enabled'])
        self.assertEqual(rows[0]['activation'], ['register_model'])
        self.assertFalse(gaps)

    def test_patch_alias_and_hardware_branch(self):
        text = 'from vllm.model import Layer as L\nTARGET=L\nif is_310p():\n TARGET.forward=Small.forward\nelse:\n TARGET.forward=Large.forward'
        rows = patch_declarations(text, 'patch')
        self.assertEqual([r['target'] for r in rows], ['vllm.model.Layer.forward'] * 2)
        self.assertEqual(rows[1]['conditions'], ['not (is_310p())'])

    def test_conditional_custom_op_subscript_retains_activation(self):
        text="def register():\n if special:\n  REGISTERED_ASCEND_OPS['GateLinear']=SpecialGate"
        rows=patch_declarations(text,'ops')
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['target'],'GateLinear')
        self.assertEqual(rows[0]['conditions'],['special'])
        self.assertEqual(rows[0]['activation'],['register'])

    def test_self_assignments_are_not_global_patches(self):
        self.assertFalse(patch_declarations('class Model:\n def __init__(self):\n  self.model=Other()', 'model'))


if __name__ == '__main__':
    unittest.main()
