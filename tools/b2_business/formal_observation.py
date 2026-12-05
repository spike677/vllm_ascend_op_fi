"""Read-only measurement extension; startup trust remains the installed plugin."""
from demoncat.runtime.vllm_ascend.worker_extension import DemonCATWorkerExtension


class FormalObservationExtension(DemonCATWorkerExtension):
    def formal_observe(self, action, options):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for
        authority = authority_for(self)
        if authority is None or not authority.authorize_operator('product-acceptance', 'optional_effect_measurement'):
            raise PermissionError('FORMAL_OBSERVATION_NOT_AUTHORIZED')
        if action not in ('effect_raw_install', 'effect_raw_begin', 'effect_raw_end', 'effect_raw_close', 'effect_raw_close_if_present'):
            raise ValueError('FORMAL_OBSERVATION_ACTION_REFUSED')
        if options.get('teacher_forcing') or options.get('baseline_cache_key'):
            raise ValueError('FORMAL_OBSERVATION_READ_ONLY_REQUIRED')
        from effect_raw_control import control
        return control(self, action, options)
