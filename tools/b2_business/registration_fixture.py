"""Registration-window observations only; product code comes from installed wheels."""
from b2_fixture import B2FixtureExtension


class RegistrationFixture(B2FixtureExtension):
    def b2_effect(self,action,options):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for
        authority=authority_for(self)
        if authority is not getattr(self,'_dcat_suite_test_authority',None) or authority is None:
            raise PermissionError('REGISTRATION_OBSERVER_TEST_AUTHORITY_REQUIRED')
        if not authority.authorize_operator('product-acceptance','optional_effect_measurement'):
            raise PermissionError('REGISTRATION_OBSERVER_NOT_AUTHORIZED')
        from effect_raw_control import control
        return control(self,action,options)

    def rows_control(self,action,options):
        if action not in ('trace_start','trace_stop'):
            raise ValueError('REGISTRATION_TRACE_ACTION_NOT_ALLOWED')
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for
        authority=authority_for(self)
        if authority is None or authority is not getattr(self,'_dcat_suite_test_authority',None):
            raise PermissionError('REGISTRATION_OBSERVER_TEST_AUTHORITY_REQUIRED')
        if not authority.authorize_operator('product-acceptance','optional_effect_measurement'):
            raise PermissionError('REGISTRATION_OBSERVER_NOT_AUTHORIZED')
        from row38_product import RowsExtension
        return RowsExtension.rows_control(self,action,options)
