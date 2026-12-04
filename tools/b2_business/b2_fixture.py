"""Validation-window-only authority and forced failure; never shipped in wheels."""
import hashlib
from pathlib import Path
from demoncat.runtime.vllm_ascend.worker_extension.deployment_extension import DemonCATWorkerExtension,initialize_deployment
from demoncat.runtime.vllm_ascend.worker_extension.deployment_startup import install_load_hook
from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for

ACTIONS={'install_persistent_runtime','register_persistent_site','register_external_site',
         'configure_product_profiles','product_binding_rpc','optional_effect_measurement',
         'install_acceptance_permit','remove_acceptance_permit','forced_model_failure'}
ACTIONS.update('qwen38.'+a for a in ('bootstrap','configure','select','audit','formal_audit','capture_start',
    'capture_stop','boundary','canary_start','canary_end','finish','environment_audit','cleanup','availability','permit'))

def initialize(worker):
    result=initialize_deployment(worker,source='BLUE_COMBINATION',
        authorize_operator=lambda op,action:op in ('product-acceptance','v2-example') and action in ACTIONS,
        operator='product-acceptance',persistent_operator='v2-example')
    worker._dcat_suite_test_authority=authority_for(worker)
    return result

class B2FixtureExtension(DemonCATWorkerExtension):
    def b2_acceptance_permit(self,mechanism,attempt,source_sha):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import install_deployment_acceptance_permit
        if mechanism not in getattr(self,'_suite_mechanisms',()) or mechanism!=getattr(self,'_suite_active',None):
            raise ValueError('TEST_SELECTED_CONFIGURED_MECHANISM_REQUIRED')
        result=install_deployment_acceptance_permit(self,authority=authority_for(self),operator='product-acceptance',
            mechanisms=[mechanism],attempt=attempt,source_manifest_sha256=source_sha)
        return dict(result,rank=self.rank,mechanism=mechanism)

    def b2_measurement(self,owner,action,options):
        from dcatpfi_effect.worker import control,ATTRIBUTE
        if action=='begin' and options==dict(phase='repeat2',teacher_forcing=False):
            # B8's existing review requires a third independent baseline.
            # Keep the extension out of the optional/public RPC; authenticate
            # the installed observer and begin a genuine separate phase.
            from dcatpfi_effect.worker import _authorize,State
            authority=_authorize(self,'product-acceptance')
            state=getattr(self,ATTRIBUTE,None)
            if (type(state)is not State or state.authority is not authority or state.owner!=owner
                or state.runner is not self.model_runner or state.model is not self.model_runner.model):
                raise ValueError('TEST_REPEAT2_OBSERVER_IDENTITY_REQUIRED')
            state.observer.begin('repeat2',teacher_forcing=False)
            return dict(rank=self.rank,owner=owner,status='MEASUREMENT_PHASE_STARTED',phase='repeat2')
        result=control(self,operator='product-acceptance',owner=owner,action=action,options=options)
        if action=='install':
            # Test-only request slices reuse the existing B8 observer. No
            # product qualification or mechanism behavior is changed.
            getattr(self,ATTRIBUTE).observer.request_hidden=getattr(self,'_b2_request_hidden',False)
        return result

    def b2_measurement_mode(self,request_hidden):
        assert type(request_hidden)is bool
        self._b2_request_hidden=request_hidden
        return dict(rank=self.rank,request_hidden=request_hidden)

    def b2_forced_failure(self,action,options):
        from forced_model_failure import control
        try:return control(self,action,options)
        except Exception as error:return dict(status='REFUSED',rank=self.rank,reason=str(error))

    def b2_trace(self,action):
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.canary import trace
        if action not in ('trace_start','trace_stop'):raise ValueError('TEST_TRACE_ACTION')
        return trace(self,action,dict(phase='normal',hash_only=True) if action=='trace_start' else {})

    def b2_installed_identity(self):
        import demoncat.runtime.vllm_ascend.worker_extension.persistent_worker_boundary as boundary
        from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import implementation_identity
        p=Path(boundary.__file__).resolve()
        assert p.is_relative_to('/opt/dcat-r2')
        return dict(rank=self.rank,implementation_runtime_sha256=implementation_identity(),
            product_path=str(p),product_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            fixture_path=__file__,fixture_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            registration_installed=False,qualification_granted=False)

# The extension is imported in each actual Worker before load_model. Only the
# existing local bootstrap API is used; no product RPC grants startup trust.
from vllm_ascend.worker.worker import NPUWorker
install_load_hook(NPUWorker,initialize)
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine import register
register()
