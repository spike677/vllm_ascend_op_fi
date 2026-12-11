"""Exercise the production Runtime -> ComponentRegistry variant boundary."""
import contextlib
import copy
import types
import unittest
from unittest import mock
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.runtime import Runtime
from fault_injection.b3.group import Group
from fault_injection.b3.recipes import RECIPES
from test_runtime_candidate import Runner

class RuntimeCompositionIdentityTests(unittest.TestCase):
    def build(self, reviewed):
        name = 'b3.row18.norm_output'
        raw = copy.deepcopy(RECIPES[name])
        self.assertNotIn('name', raw)
        runner = Runner()
        pairs = [('layers.0.input_layernorm', runner.model.layers[0].input_layernorm)]
        registry = ComponentRegistry(None)
        resolver = types.SimpleNamespace(resolve=lambda scope:pairs, binding_reports={}, exclusions={})
        with contextlib.ExitStack() as ctx:
            ctx.enter_context(mock.patch.dict(RECIPES, {name:raw}, clear=True))
            ctx.enter_context(mock.patch.object(runner.model, 'parameters', return_value=iter([
                types.SimpleNamespace(device=types.SimpleNamespace(type='npu'))])))
            ctx.enter_context(mock.patch('fault_injection.b3.component_registry.ComponentRegistry', return_value=registry))
            ctx.enter_context(mock.patch('fault_injection.b3.runtime.SemanticTargets', return_value=resolver))
            role = ctx.enter_context(mock.patch.object(registry,'role',return_value={
                'model_wiring':{'reviewed_internal_names':reviewed}}))
            composed = ctx.enter_context(mock.patch('fault_injection.b3.composition_gate.from_protocols',
                return_value={'eligible_for_role_trial':True,'missing':[]}))
            ctx.enter_context(mock.patch('fault_injection.b3.tp_execution_policy.initialize'))
            ctx.enter_context(mock.patch('fault_injection.b3.opaque_consumers.validated_reader',return_value=None))
            ctx.enter_context(mock.patch('fault_injection.b3.sharding_facts.collect',return_value={}))
            ctx.enter_context(mock.patch('fault_injection.b3.environment_runtime.evaluate',
                side_effect=lambda r,n,p,e:dict(allowed=e['supported'],reason=e.get('reason'))))
            runtime=Runtime(types.SimpleNamespace(rank=0,model_runner=runner),readonly=True,
                group=Group((0,1),0),exchange=lambda value:[dict(value,rank=i) for i in (0,1)])
            self.assertEqual(RECIPES[name],raw)
            self.assertNotIn('name',RECIPES[name])
        return runtime,role,composed

    def test_runtime_supplies_exact_name_to_real_registry_preflight(self):
        name='b3.row18.norm_output'
        runtime,role,composed=self.build([name])
        self.assertTrue(runtime.catalogue[name]['supported'],runtime.catalogue[name])
        role.assert_called_once_with(RECIPES[name]['scope'],internal_name=name)
        self.assertEqual(composed.call_args.args[0]['name'],name)

    def test_different_reviewed_variant_still_refuses_before_binding(self):
        name='b3.row18.norm_output'
        runtime,role,composed=self.build(['b3.row18.other'])
        self.assertFalse(runtime.catalogue[name]['supported'])
        self.assertIn('M2_VARIANT_COMPOSITION_REVIEW_REQUIRED:'+name,runtime.catalogue[name]['reason'])
        composed.assert_not_called()
        self.assertNotIn(name,runtime.target_cache)
        self.assertIsNone(runtime.owner)
        self.assertEqual(runtime.snapshots,[])

if __name__=='__main__':unittest.main()
