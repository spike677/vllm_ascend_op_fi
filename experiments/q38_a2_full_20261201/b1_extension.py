"""A2 test-only extension; no public RPC can manufacture deployment trust."""
import hashlib,json,os
from pathlib import Path
from shared_profile_control import SharedProfileExtension
from dcatpfi_effect.worker import EffectWorkerExtension

class B1Extension(EffectWorkerExtension,SharedProfileExtension):
    def suite_control(self,action,options):
        if action!='initialize':return super().suite_control(action,options)
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for,configure_deployment_acceptance
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.bootstrap import bind,idle
        if options or authority_for(self) is not None:raise ValueError('B1_INITIALIZE_ONCE')
        if os.environ.get('DCAT_B1_TEST_WINDOW')!='1':raise PermissionError('B1_TEST_AUTHORITY_REQUIRED')
        authority=configure_deployment_acceptance(self,source='BLUE_COMBINATION',authorize_operator=lambda p,a:p in ('product-acceptance','v2-example'))
        self._dcat_suite_test_authority=authority
        bind(self,authority=authority,product_operator='product-acceptance',persistent_operator='v2-example')
        return idle(self)

    def b1_review_control(self,action,options):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.bootstrap import idle
        from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import install,implementation_identity
        authority=authority_for(self)
        if os.environ.get('DCAT_B1_TEST_WINDOW')!='1' or authority is not getattr(self,'_dcat_suite_test_authority',None) or authority is None:raise PermissionError('B1_TEST_AUTHORITY_REQUIRED')
        idle(self)
        if action=='capture' and options=={}:
            from environment_review_capture import capture
            reference=json.loads(Path('/source/b1/reference.json').read_bytes())
            inventory=json.loads(Path('/source/b1/inventory.json').read_bytes())
            review_sha=hashlib.sha256(Path('/source/b1/impact-review.json').read_bytes()).hexdigest()
            result=capture(self,reference,inventory,review_sha256=review_sha)
            result['runtime_sha256']=implementation_identity();return result
        if action=='install' and set(options)=={'sha256','scenario'} and options['scenario'] in ('normal','unverified'):
            from formal_probe import host_identity
            path=Path('/evidence')/options['scenario']/'formal-registry.json'
            return install(self,authority=authority,operator='product-acceptance',path=path,expected_sha256=options['sha256'],observe_host=host_identity,
                native_paths={k:'/source/native/'+v for k,v in dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so').items()})
        raise ValueError('B1_REVIEW_ACTION_REFUSED')
