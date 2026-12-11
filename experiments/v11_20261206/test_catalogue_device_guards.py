"""Device-branch admission simulations; never hardware or consumption evidence."""
import contextlib
import types
import unittest
from unittest import mock
import torch
import sys

from fault_injection.b3.runtime import Runtime
from fault_injection.b3.group import Group
from fault_injection.b3.recipes import RECIPES
from demoncat.runtime.vllm_ascend.worker_extension.serving_context import ContextRefused
from test_runtime_candidate import Runner
from test_prepared_runtime import AscendW8A8DynamicLinearMethod


class AscendAttentionBackendImpl:
    pass


class DeviceTaggedTensor(torch.Tensor):
    @property
    def device(self):return types.SimpleNamespace(type='npu')


class DeviceSourceGuardTests(unittest.TestCase):
    def setUp(self):
        self.r=types.SimpleNamespace(model_device=types.SimpleNamespace(type='npu'))

    def reject(self,module,fn,args,reason):
        with mock.patch.object(module,'source_matches',return_value=False) as source:
            with self.assertRaisesRegex(ValueError,reason):fn(self.r,*args)
            self.assertGreater(source.call_count,0)

    def test_attention_device_source_branch(self):
        from fault_injection.b3 import attention
        self.reject(attention,attention.validate,[AscendAttentionBackendImpl()],'B3_ATTENTION_SOURCE_CHANGED')

    def test_quant_device_source_branch(self):
        from fault_injection.b3 import quant
        module=types.SimpleNamespace(quant_method=types.SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()))
        self.reject(quant,quant.validate_pairs,[[('site',module)]],'B3_QUANT_SCHEME_SOURCE_CHANGED')

    def test_prepared_device_source_branch(self):
        from fault_injection.b3 import prepared_runtime
        self.reject(prepared_runtime,prepared_runtime.declared_prepared_type,[AscendW8A8DynamicLinearMethod()],'M4_PREPARED_DECLARATION_SOURCE_CHANGED')

    def test_rope_device_source_branch_and_bind_recheck(self):
        from fault_injection.b3 import rope,rope_contracts
        module=Runner().model.layers[0]
        module.rotary_emb=types.SimpleNamespace(cos_sin_cache=torch.ones(4,4))
        self.reject(rope,rope.validate,[module],'B3_FUSED_ROPE_SOURCE_CHANGED')
        self.reject(rope_contracts,rope_contracts.validate_parent,[module],'B3_FUSED_ROPE_SOURCE_CHANGED')

    def test_native_device_source_branch(self):
        from fault_injection.b3 import native
        self.r.modules=dict(Runner().model.named_modules())
        self.reject(native,native.validate_residual_sources,[],'B3_NATIVE_RESIDUAL_SOURCE_CHANGED')

    def test_weight_scale_device_source_branch(self):
        from fault_injection.b3 import weights
        scale=torch.ones(4,dtype=torch.bfloat16).as_subclass(DeviceTaggedTensor)
        m=types.SimpleNamespace(weight_scale=scale,weight_scale_fp32=scale.float(),
            quant_method=types.SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()))
        self.reject(weights,weights.prepare_metadata,[[('site',m)]],'B3_WEIGHT_SCALE_SOURCE_CHANGED')

    def test_mla_device_source_branch(self):
        from fault_injection.b3 import mla_admission
        self.r.group=Group((0,1),0);self.r.model=Runner().model
        self.r.runner=types.SimpleNamespace(vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(
            enable_expert_parallel=False,prefill_context_parallel_size=1,decode_context_parallel_size=1)))
        resolver=types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=types.SimpleNamespace(kv_a_proj_with_mqa=object()))])
        result=mla_admission.validate_recipe(self.r,resolver,'b3.row18.norm_output')
        self.assertTrue(result['component_validation_required'])
        self.assertFalse(result['qualification_granted'])

    def test_opaque_probe_device_import_failure_is_reported_not_silently_passed(self):
        from fault_injection.b3 import opaque_consumers
        with mock.patch.dict(sys.modules,{'vllm_ascend.device.device_op':None}):
            with self.assertRaises(ImportError):opaque_consumers.validated_reader(self.r)

    def test_runner_source_verification_is_required_for_device(self):
        from fault_injection.b3 import runner_adapters
        self.r.runner=Runner()
        with mock.patch('fault_injection.b3.runner_source_contracts.verify_runner',side_effect=ValueError('UNPROVEN')) as guard:
            with self.assertRaisesRegex(ValueError,'UNPROVEN'):runner_adapters.select_adapter(self.r)
            guard.assert_called_once()


class CatalogueDeviceGuardTests(unittest.TestCase):
    def build(self, error, device='npu'):
        runner = Runner()
        runner.model.lm_head = torch.nn.Linear(8, 16, bias=False).to(torch.bfloat16)
        runner.model.lm_head.weight.requires_grad_(False)
        runner.model.lm_head.quant_method = types.SimpleNamespace()
        selected = {k:v for k,v in RECIPES.items()
                    if v['handler']=='vocabulary_zero' or k=='b3.row18.norm_output'}
        with contextlib.ExitStack() as ctx:
            # This fixture isolates downstream provider failures. M2 software
            # and component identity has its own real registry rejection tests.
            ctx.enter_context(mock.patch('fault_injection.b3.component_registry.ComponentRegistry', return_value=None))
            # Device-tag simulation has no vLLM startup; TP identity is tested separately.
            ctx.enter_context(mock.patch('fault_injection.b3.tp_execution_policy.initialize'))
            # Only the initial device tag is simulated. All tensor storage is CPU.
            ctx.enter_context(mock.patch.object(runner.model, 'parameters', return_value=iter([
                types.SimpleNamespace(device=types.SimpleNamespace(type=device))])))
            ctx.enter_context(mock.patch.dict(RECIPES, selected, clear=True))
            ctx.enter_context(mock.patch('fault_injection.b3.opaque_consumers.validated_reader', return_value=None))
            ctx.enter_context(mock.patch.object(Runtime, '_pin_control_boundaries'))
            ctx.enter_context(mock.patch('fault_injection.b3.environment_runtime.evaluate',
                side_effect=lambda r,n,p,e:dict(allowed=e['supported'],reason=e.get('reason'))))
            guard = ctx.enter_context(mock.patch(
                'demoncat.runtime.vllm_ascend.worker_extension.qwen38.lm_head_provider.audit_sources',
                side_effect=error))
            r = Runtime(types.SimpleNamespace(rank=0,model_runner=runner),
                        group=Group((0,1),0),exchange=lambda v:[dict(v,rank=i) for i in (0,1)],mode='acceptance')
            return r,guard.call_count,next(k for k,v in selected.items() if v['handler']=='vocabulary_zero')

    def test_device_context_refusal_is_local_and_cannot_enable(self):
        r,calls,name=self.build(ContextRefused('LM_HEAD_SOURCE_CHANGED'))
        self.assertEqual(calls,1)
        self.assertEqual(r.catalogue[name]['reason'],'LM_HEAD_SOURCE_CHANGED')
        self.assertFalse(r.catalogue[name]['supported'])
        self.assertNotIn(name,r.target_cache)
        self.assertTrue(r.catalogue['b3.row18.norm_output']['supported'])
        with self.assertRaisesRegex(ValueError,'LM_HEAD_SOURCE_CHANGED'):
            r.enable(name,'test-owner',1)
        self.assertIsNone(r.owner)
        self.assertEqual(r.snapshots,[])

    def test_ordinary_discovery_errors_are_local_and_retained(self):
        for error in (RuntimeError('UNEXPECTED_INITIALIZATION_BUG'), OSError('SOURCE_READ_FAILED'),
                      ModuleNotFoundError('missing module'), TypeError('bad type')):
            with self.subTest(error=type(error).__name__):
                r,_,name=self.build(error)
                row=r.catalogue[name]
                self.assertEqual(row['environment']['state'],'unavailable')
                self.assertIn(type(error).__name__,row['discovery_failure']['exception_type'])
                self.assertIn(str(error),row['discovery_failure']['traceback'])
                self.assertTrue(r.catalogue['b3.row18.norm_output']['supported'])
                with self.assertRaises(ValueError):r.enable(name,'owner',1)
                self.assertIsNone(r.owner)

    def test_process_interrupt_is_not_swallowed(self):
        with self.assertRaises(KeyboardInterrupt):self.build(KeyboardInterrupt())

    def test_cpu_branch_does_not_call_device_source_audit(self):
        r,calls,name=self.build(ContextRefused('SHOULD_NOT_RUN'),'cpu')
        self.assertEqual(calls,0)
        # Fixture lacks the real vocabulary metadata: this is not device admission.
        self.assertNotEqual(r.catalogue.get(name,{}).get('reason'),'SHOULD_NOT_RUN')


if __name__=='__main__':unittest.main()
