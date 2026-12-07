import unittest
from fault_injection.b3.capability_inventory import build_inventory
from fault_injection.b3.deployment_bindings import DeploymentBindings
from fault_injection.b3.recipes import RECIPES
from fault_injection.b3.environment import fingerprint
from test_contract_topology import fixture
from test_shared_contracts import Model, groups

class ExecutionModeTests(unittest.TestCase):
    def test_inventory_uses_actual_boolean_only(self):
        for value,expected in [(True,'eager'),(False,'non_eager'),(None,None),('true',None)]:
            inv=build_inventory(Model(),topology=groups(),environment={'launch':{'enforce_eager':value}})
            self.assertEqual(inv['features']['execution_mode']['value'],expected)
    def test_non_eager_or_missing_never_opens_even_with_all_contract_proofs(self):
        for value in ['non_eager',None]:
            d=fixture(2);d.inventory['features']['execution_mode']['value']=value
            d.inventory['sha256']=fingerprint({k:v for k,v in d.inventory.items() if k!='sha256'})
            report=d.report(RECIPES)
            for name,row in report['public_names'].items():
                if row['state']!='unavailable':
                    self.assertEqual(row['state'],'unknown',name)
                    self.assertEqual(row['reason'],'需要 eager',name)
                self.assertFalse(row['allowed'],name)
    def test_eager_keeps_existing_unknown_dependencies(self):
        d=fixture(2)
        self.assertTrue(d.report(RECIPES)['public_names']['norm.output_gain']['allowed'])
        d.observe_failure('C01','NO_ACTUAL_FORWARD')
        self.assertFalse(d.report(RECIPES)['public_names']['norm.output_gain']['allowed'])
