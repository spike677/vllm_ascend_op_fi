"""Test authorization and observation; execution/bootstrap live in the product."""
import os
from kv_rows_product import KVRowsExtension
from wave_quant import QuantExtension
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.catalog import persistent_factories
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.bootstrap import bind, configure, control, idle


class SharedProfileExtension(KVRowsExtension, QuantExtension):
    def installed_wheel_origins(self):
        from installed_wheel_probe import observe
        return observe(self.rank)

    def forced_model_failure(self, action, options):
        from forced_model_failure import control as force
        # Test control refuses structurally instead of terminating an executor.
        try:return force(self, action, options)
        except Exception as error:
            return dict(status='FORCED_FAILURE_REFUSED',rank=self.rank,reason=str(error))

    def sampler_read_diagnostic(self, action):
        from sampler_read_diagnostic import control as diagnostic
        return diagnostic(self, action)

    def entry_census_audit(self):
        from entry_census import worker_audit
        return worker_audit(self)

    def suite_control(self, action, options):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for, configure_deployment_acceptance
        if action == 'initialize':
            if options or authority_for(self) is not None or hasattr(self, '_demoncat_worker_fault_runtime'):
                raise ValueError('SUITE_INITIALIZE_BEFORE_FIRST_PRODUCT_RPC_REQUIRED')
            authority = configure_deployment_acceptance(self, source='BLUE_COMBINATION',
                authorize_operator=lambda p,a:p in ('product-acceptance','v2-example'))
            self._dcat_suite_test_authority=authority
            from formal_probe import enabled, install
            if enabled():self._formal_install_proof=install(self,authority)
            bind(self, authority=authority, product_operator='product-acceptance', persistent_operator='v2-example')
            return idle(self)
        if action == 'formal_audit':
            from formal_probe import audit
            return audit(self)
        if action == 'formal_negatives':
            from formal_probe import negatives
            return negatives(self)
        if action == 'configure':
            result = configure(self, options, operator='product-acceptance')
            proof = None
            if '3.act_fn_output_mantissa3_round' in options['mechanisms']:
                from mantissa3_probe import arithmetic_proof
                proof = arithmetic_proof(self.rank)
            result['mantissa3_arithmetic'] = proof
            return result
        return control(self, action, options, operator='product-acceptance')

    def demoncat_persistent_example(self, action, options):
        if action.startswith('effect_raw_'):
            from effect_raw_control import control as observe
            return observe(self, action, options)
        return control(self, action, options, operator='v2-example')
