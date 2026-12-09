"""Read-only recipe failures cannot grant admission or conceal shared failures."""
import ast
import types
import unittest
from unittest import mock
from pathlib import Path
from fault_injection.b3.discovery import record,describe_error
from fault_injection.b3.recipes import RECIPES
from fault_injection.b3.entry_contract_catalog import REGISTRY
from test_contract_runtime import runtimes,run_all,NAME
import test_catalogue_device_guards as catalogue_guards
from fault_injection.b3.runtime import Runtime
from dcatpfi_tools.b3_cli import render,parse

class DiscoveryIsolationTests(unittest.TestCase):
    def test_one_rank_failure_refuses_both_without_writes(self):
        rows=runtimes(2)
        record(rows[1],NAME,ModuleNotFoundError('missing backend'),'recipe_initialization')
        results=run_all(rows)
        self.assertTrue(all(isinstance(r,ValueError) and 'missing backend' in str(r) for r in results))
        for row in rows:
            self.assertIsNone(row.owner)
            self.assertEqual(row.snapshots,[])

    def test_report_keeps_65_names_and_first_failure(self):
        runtime=runtimes(1)[0];store=runtime.contract_store
        initial_failures=set(store.discovery_failures)
        original=store.recipe_state
        def broken(name,definition):
            if name==NAME:raise OSError('first failure')
            return original(name,definition)
        with mock.patch.object(store,'recipe_state',side_effect=broken):
            report=store.report(RECIPES)
        self.assertEqual(len(report['public_names']),65)
        public=REGISTRY['recipes'][NAME]['public_name']
        self.assertEqual(report['public_names'][public]['state'],'unavailable')
        self.assertEqual(set(store.discovery_failures)-initial_failures,{NAME})
        entry=record(runtime,NAME,RuntimeError('later failure'),'bootstrap')
        self.assertEqual(entry['reason'],'first failure')
        self.assertEqual(store.recipe_state(NAME,RECIPES[NAME])['state'],'unavailable')
        self.assertIn('OSError',entry['discovery_failure']['traceback'])
        self.assertNotIn(NAME,runtime.target_cache)

    def test_description_and_environment_failures_remove_cached_target(self):
        helper=catalogue_guards.CatalogueDeviceGuardTests()
        original=Runtime._describe
        def bad_description(runtime,name,pairs):
            if name==NAME:raise TypeError('bad description')
            return original(runtime,name,pairs)
        with mock.patch.object(Runtime,'_describe',bad_description):
            runtime,_,_=helper.build(ValueError('other unavailable'))
        self.assertNotIn(NAME,runtime.target_cache)
        self.assertEqual(runtime.catalogue[NAME]['environment']['state'],'unavailable')
        self.assertIn('bad description',runtime.catalogue[NAME]['discovery_failure']['traceback'])

    def test_environment_evaluation_failure_is_local(self):
        from test_runtime_candidate import Runner
        from fault_injection.b3.group import Group
        from fault_injection.b3 import environment_runtime
        original=environment_runtime.evaluate
        def broken(runtime,name,pairs,entry):
            if name==NAME:raise OSError('environment read failed')
            return original(runtime,name,pairs,entry)
        with mock.patch.object(environment_runtime,'evaluate',side_effect=broken):
            runtime=Runtime(types.SimpleNamespace(rank=0,model_runner=Runner()),group=Group((0,),0),exchange=lambda r:[r],readonly=True)
        self.assertNotIn(NAME,runtime.target_cache)
        self.assertEqual(runtime.catalogue[NAME]['reason'],'environment read failed')
        self.assertEqual(len(runtime.catalogue),67)

    def test_optional_probe_failure_disables_only_dependent_recipes(self):
        from test_runtime_candidate import Runner
        from fault_injection.b3.group import Group
        baseline=Runtime(types.SimpleNamespace(rank=0,model_runner=Runner()),group=Group((0,),0),exchange=lambda r:[r],readonly=True)
        with mock.patch('fault_injection.b3.opaque_consumers.validated_reader',side_effect=OSError('probe read failed')):
            runtime=Runtime(types.SimpleNamespace(rank=0,model_runner=Runner()),group=Group((0,),0),exchange=lambda r:[r],readonly=True)
        self.assertEqual(runtime.catalogue[NAME]['reason'],'probe read failed')
        self.assertIn('OSError',runtime.catalogue[NAME]['discovery_failure']['exception_type'])
        self.assertEqual(len(runtime.catalogue),67)
        for name,definition in RECIPES.items():
            if definition['kind'] not in ('transient','quant','input','matmul','attention','alias','rope'):
                self.assertEqual(runtime.catalogue[name]['supported'],baseline.catalogue[name]['supported'])
                self.assertEqual(runtime.catalogue[name].get('reason'),baseline.catalogue[name].get('reason'))

    def test_bootstrap_failure_and_unproven_foundation_are_both_rendered(self):
        runtime=runtimes(1)[0]
        runtime.contract_store.observe_failure('C36','UNPROVEN')
        record(runtime,NAME,ModuleNotFoundError('missing backend'),'bootstrap')
        entry=runtime.inspect(NAME)
        self.assertEqual(entry['foundation_reason'],'FOUNDATION_UNPROVEN')
        result=dict(exit_code=0,ranks=[dict(rank=0,value=entry)])
        text='\n'.join(render(parse(['show','activation.norm.gain']),result))
        self.assertIn('missing backend',text)
        self.assertIn('FOUNDATION_UNPROVEN',text)
        bootstrap=runtime.bootstrap()
        result['ranks'][0]['value']=bootstrap
        text='\n'.join(render(parse(['list']),result))
        self.assertIn('missing backend',text)
        self.assertIn('FOUNDATION_UNPROVEN',text)

    def test_shared_identity_and_audit_failures_still_propagate(self):
        runtime=runtimes(1)[0]
        with mock.patch.object(runtime,'audit',side_effect=RuntimeError('audit failure')):
            with self.assertRaisesRegex(RuntimeError,'audit failure'):runtime.bootstrap()
        with mock.patch.object(runtime,'_identity_current',side_effect=RuntimeError('binding failure')):
            with self.assertRaisesRegex(RuntimeError,'binding failure'):runtime.bootstrap()
            with self.assertRaisesRegex(RuntimeError,'binding failure'):runtime.inspect(NAME)

    def test_unaffected_recipe_can_complete_normal_cycle(self):
        rows=runtimes(2)
        other=next(n for n in RECIPES if n!=NAME)
        for row in rows:record(row,other,ImportError('missing optional'),'recipe_initialization')
        results=run_all(rows)
        self.assertTrue(all(isinstance(r,dict) for r in results),results)
        for row in rows:self.assertTrue(row.clean('owner',1)['restored'])

if __name__=='__main__':unittest.main()
