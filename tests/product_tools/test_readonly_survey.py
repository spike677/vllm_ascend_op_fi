import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/overnight_20261203'))
from readonly_survey import native_probe,ReadonlySurveyExtension,inventory,tensor_metadata,runtime_metadata,static_flags,dispatch_metadata,moe_metadata,group_metadata

class ReadonlySurveyTests(unittest.TestCase):
    def test_moe_metadata_records_cached_tensor_and_group_without_property_or_values(self):
        import torch
        from types import SimpleNamespace
        class Runner(torch.nn.Module):
            @property
            def is_internal_router(self):raise AssertionError('do not execute router property')
        gate=torch.nn.Module();gate.weight_fp32=torch.ones(2,3)
        runner=Runner();runner._gate=gate
        runner.moe_config=SimpleNamespace(tp_size=2,ep_size=1,tp_group=SimpleNamespace(ranks=[0,1],rank_in_group=0,world_size=2))
        with patch.object(torch.Tensor,'cpu',side_effect=AssertionError('no tensor reads')):
            result=moe_metadata(runner,{'model.layers.1.mlp.gate':gate})
        self.assertTrue(result['flags']['is_internal_router']['value_unread'])
        self.assertEqual(result['stored_gate']['observed_module_paths'],['model.layers.1.mlp.gate'])
        self.assertEqual(result['stored_gate']['weight_fp32']['shape'],[2,3])
        self.assertFalse(result['stored_gate']['weight_fp32']['tensor_bytes_read'])
        self.assertEqual(result['config_groups']['tp_group']['members'],[0,1])
        self.assertFalse(result['config_groups']['ep_group']['present'])
    def test_group_members_are_observed_not_fabricated_from_world_size(self):
        from types import SimpleNamespace
        class Group:
            world_size=2
            @property
            def ranks(self):raise AssertionError('do not invoke group descriptor')
        self.assertIsNone(group_metadata(Group())['members'])
        self.assertIsNone(group_metadata(SimpleNamespace(world_size=2,ranks=['0','1']))['members'])
        self.assertEqual(group_metadata(None),{'present':False})
    def test_gate_cache_descriptor_is_unknown_not_absent(self):
        from types import SimpleNamespace
        class Gate:
            @property
            def weight_fp32(self):raise AssertionError('do not execute cache descriptor')
        result=moe_metadata(SimpleNamespace(_gate=Gate()),{})['stored_gate']['weight_fp32']
        self.assertTrue(result['present'])
        self.assertTrue(result['value_unread'])
        result=moe_metadata(SimpleNamespace(_gate=SimpleNamespace()),{})['stored_gate']['weight_fp32']
        self.assertEqual(result,{'present':False})
    def test_dispatch_records_bound_target_without_calling_it(self):
        class Conv:
            enable_linear=False
            def forward_oot(self,x):raise AssertionError('must not compute')
            def forward_native(self,x):raise AssertionError('must not compute')
        obj=Conv();obj._forward_method=obj.forward_oot
        result=dispatch_metadata(obj)
        selected=result['methods']['_forward_method']
        self.assertTrue(selected['bound_to_this_object'])
        self.assertEqual(selected['qualname'],Conv.forward_oot.__qualname__)
        self.assertEqual(selected['sha256'],result['methods']['forward_oot']['sha256'])
        self.assertTrue(selected['class_function_matches']['forward_oot'])
        self.assertFalse(selected['class_function_matches']['forward_native'])
        self.assertFalse(result['methods_executed'])
        obj._forward_method=Conv().forward_oot
        self.assertFalse(dispatch_metadata(obj)['methods']['_forward_method']['bound_to_this_object'])
    def test_same_qualname_is_not_function_identity(self):
        import types
        class Conv:
            def forward_oot(self,x):raise AssertionError('must not compute')
        original=Conv.forward_oot
        forged=types.FunctionType(original.__code__,original.__globals__,original.__name__)
        forged.__qualname__=original.__qualname__
        obj=Conv();obj._forward_method=types.MethodType(forged,obj)
        result=dispatch_metadata(obj)['methods']['_forward_method']
        self.assertTrue(result['bound_to_this_object'])
        self.assertEqual(result['qualname'],original.__qualname__)
        self.assertFalse(result['class_function_matches']['forward_oot'])
    def test_dispatch_does_not_execute_descriptor_or_treat_wrapper_as_bound_method(self):
        class Proxy:
            @property
            def forward(self):raise AssertionError('descriptor invoked')
        obj=Proxy();obj._forward_method=lambda x:x
        result=dispatch_metadata(obj)
        self.assertTrue(result['methods']['forward']['callable_unread'])
        self.assertIsNone(result['methods']['_forward_method']['bound_to_this_object'])
    def test_runtime_metadata_never_invokes_runner_properties(self):
        from types import SimpleNamespace
        class Runner:
            use_async_scheduling=False
            speculative_config=None
            supports_mm_inputs=False
            @property
            def uses_mrope(self):raise AssertionError('descriptor invoked')
        result=runtime_metadata(SimpleNamespace(model_runner=Runner()))
        self.assertEqual(result['runner_flags']['use_async_scheduling']['value'],False)
        self.assertTrue(result['runner_flags']['speculative_config']['present'])
        self.assertIsNone(result['runner_flags']['speculative_config']['value'])
        self.assertTrue(result['runner_flags']['uses_mrope']['value_unread'])
    def test_static_false_is_distinct_from_missing_and_none_is_recorded(self):
        from types import SimpleNamespace
        values=static_flags(SimpleNamespace(use_mla_rope=False,speculative_config=None),('use_mla_rope','speculative_config','missing'))
        self.assertTrue(values['use_mla_rope']['present'])
        self.assertTrue(values['speculative_config']['present'])
        self.assertFalse(values['missing']['present'])
    def test_registered_parameters_buffers_and_child_modules_are_observed(self):
        import torch
        from types import SimpleNamespace
        model=torch.nn.Module();model.proj=torch.nn.Linear(2,3)
        model.proj.register_buffer('weight_scale',torch.ones(3))
        model.proj.q_norm=torch.nn.Identity()
        worker=SimpleNamespace(rank=0,model_runner=SimpleNamespace(model=model))
        from contextlib import ExitStack
        with ExitStack() as stack:
            for method in ('cpu','numpy','clone','detach','data_ptr','item'):
                stack.enter_context(patch.object(torch.Tensor,method,side_effect=AssertionError('no tensor reads')))
            result=inventory(worker)
        row=next(x for x in result['modules'] if x['path']=='proj')
        self.assertTrue({'weight','weight_scale','q_norm'}.issubset(row['attributes']))
        self.assertEqual(row['registered_tensors']['weight']['shape'],[3,2])
        self.assertEqual(row['registered_tensors']['weight_scale']['registry'],'_buffers')
        self.assertFalse(row['registered_tensors']['weight']['tensor_bytes_read'])
    def test_inventory_does_not_invoke_plugin_properties(self):
        import torch
        from types import SimpleNamespace
        class Wrapped(torch.nn.Module):
            @property
            def quant_method(self):raise AssertionError('descriptor invoked')
            @property
            def impl(self):raise AssertionError('descriptor invoked')
        result=inventory(SimpleNamespace(rank=1,model_runner=SimpleNamespace(model=Wrapped())))
        self.assertEqual(result['modules'][0]['objects'],{})
    def test_unknown_tensor_like_type_is_not_dereferenced(self):
        class Unknown:
            @property
            def shape(self):raise AssertionError('unreviewed metadata invoked')
        self.assertEqual(tensor_metadata(Unknown())['metadata_status'],'UNREVIEWED_TENSOR_TYPE')
    def test_unknown_native_bytes_never_dlopen(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'lib.so';p.write_bytes(b'changed')
            with patch('readonly_survey.subprocess.run',side_effect=AssertionError('must not load unreviewed bytes')):
                self.assertEqual(native_probe(p,'0'*64,['symbol'])['status'],'NEEDS_ADAPTATION')
    def test_missing_symbol_is_not_applicable_and_never_invoked(self):
        with tempfile.TemporaryDirectory() as t:
            import hashlib
            p=Path(t)/'lib.so';p.write_bytes(b'reviewed')
            result=type('P',(),{'returncode':0,'stdout':b'loader output\nDCAT_NATIVE_SYMBOLS={"symbol": false}\nshutdown output','stderr':b''})()
            with patch('readonly_survey.subprocess.run',return_value=result) as command:
                r=native_probe(p,hashlib.sha256(p.read_bytes()).hexdigest(),['symbol'])
                self.assertEqual(r['status'],'NEEDS_ADAPTATION');self.assertFalse(r['calls_executed'])
                self.assertNotIn('getattr(lib',command.call_args.args[0][2])
    def test_readonly_rpc_has_no_arbitrary_path_or_authority_input(self):
        import inspect,os
        self.assertEqual(list(inspect.signature(ReadonlySurveyExtension.dcat_readonly_survey).parameters),['self'])
        obj=ReadonlySurveyExtension();obj.rank=0
        with patch.dict(os.environ,{'DCAT_NIGHT_READONLY':'0'}):
            self.assertEqual(obj.dcat_readonly_survey()['status'],'REFUSED')

if __name__=='__main__':unittest.main()
