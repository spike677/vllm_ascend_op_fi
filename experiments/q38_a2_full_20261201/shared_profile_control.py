"""Trusted, test-only bootstrap for one model load across a scheduler profile.

Uses existing registration and v2 Runtime APIs. It never replaces authority,
profiles, a live Runtime, or an owned wrapper to move to the next mechanism.
The host must call initialize before its first product RPC, collect an actual
census and canary, configure once, and drain/detach between selections.
"""
import os
from kv_rows_product import KVRowsExtension,ROW14_VARIANTS,ROW40_VARIANTS
from wave_quant import QuantExtension


def idle(worker):
    """Fail closed before a test changes only its selected context."""
    runtime=getattr(worker,'_demoncat_worker_fault_runtime',None)
    if runtime is None:raise ValueError('SUITE_RUNTIME_NOT_INITIALIZED')
    if runtime._leases or runtime._tenants or runtime._census is not None:
        raise ValueError('SUITE_PREVIOUS_RUNTIME_NOT_RELEASED')
    if getattr(worker,'_demoncat_continuous_bindings',{}):
        raise ValueError('SUITE_PREVIOUS_BINDING_NOT_RELEASED')
    if hasattr(worker,'_v2_active_kv_provider') or getattr(worker,'_v2_page_tickets',{}):
        raise ValueError('SUITE_PREVIOUS_KV_OWNERSHIP_REMAINS')
    for obj,names in ((worker,('_effect_raw','_row_trace_hooks','_persistent_census')),
        (worker.model_runner,('execute_model','sample_tokens','_preprocess')),
        (worker.model_runner.model,('compute_logits',))):
        if any(n in vars(obj) for n in names):raise ValueError('SUITE_PREVIOUS_OBSERVER_OR_WRAPPER_REMAINS')
    boundary=getattr(worker,'_v2_example_boundary',{})
    if boundary and (boundary.get('accepting') is not False or boundary.get('inflight')!=0):
        raise ValueError('SUITE_PERSISTENT_BOUNDARY_NOT_DRAINED')
    return dict(rank=worker.rank,pid=os.getpid(),leases=0,owners=0,bindings=0,wrappers=0)


def persistent_factories():
    from parameter_provider import Row21Provider
    from weight_body_provider import WeightBodyProvider
    from lm_head_provider import LMHeadProvider
    from kv_rows_provider import Row14Provider
    from kv_misdirect_provider import Row40Provider
    values={'row21_param_perturb':Row21Provider,'row2_faulty_requant':WeightBodyProvider,
        'row2_param_perturb':WeightBodyProvider,'row12_lm_head_weight':LMHeadProvider}
    values.update({v:Row14Provider for v in ROW14_VARIANTS})
    values.update({v:Row40Provider for v in ROW40_VARIANTS})
    return {'external.'+name:factory for name,factory in values.items()}


class SharedProfileExtension(KVRowsExtension,QuantExtension):
    def entry_census_audit(self):
        from entry_census import worker_audit
        return worker_audit(self)
    def suite_control(self,action,options):
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import (
            authority_for,configure_deployment_acceptance)
        from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import (
            install_persistent_runtime,register_persistent_site,PersistentSite)
        from demoncat.runtime.vllm_ascend.worker_extension.external_provider import (
            register_external_site,ExternalSite,factory_sha256)
        from demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance import observe_deployment
        from demoncat.runtime.vllm_ascend.worker_extension.product_binding import configure_product_profiles
        if action=='initialize':
            if options or authority_for(self) is not None or hasattr(self,'_demoncat_worker_fault_runtime'):
                raise ValueError('SUITE_INITIALIZE_BEFORE_FIRST_PRODUCT_RPC_REQUIRED')
            authority=configure_deployment_acceptance(self,source='BLUE_COMBINATION',
                authorize_operator=lambda p,a:p in ('product-acceptance','v2-example'))
            install_persistent_runtime(self,authority=authority,operator='v2-example')
            self._suite_configured=False
            return idle(self)
        authority=authority_for(self)
        if authority is None or not hasattr(self,'_suite_configured'):
            raise ValueError('SUITE_TRUSTED_INITIALIZATION_REQUIRED')
        if action=='audit':
            if options:raise ValueError('SUITE_AUDIT_NO_OPTIONS')
            return idle(self)
        if action=='select':
            if set(options)!={'mechanism'} or options['mechanism'] not in getattr(self,'_suite_mechanisms',()):
                raise ValueError('SUITE_MECHANISM_NOT_CONFIGURED')
            proof=idle(self)
            name=options['mechanism']
            if name in self._suite_persistent:
                self._v2_example_mechanism=name
            self._suite_active=name
            return dict(proof,mechanism=name)
        if action!='configure' or self._suite_configured:
            raise ValueError('SUITE_CONFIGURE_EXACTLY_ONCE')
        if set(options)!={'mechanisms','censuses','canary_tokens','native_library','native_sha256'}:
            raise ValueError('SUITE_CONFIGURE_FIELDS')
        idle(self)
        names=options['mechanisms']
        if type(names) is not list or not names or len(names)!=len(set(names)):
            raise ValueError('SUITE_EXPLICIT_DISTINCT_MECHANISMS_REQUIRED')
        tokens=options['canary_tokens']
        if type(tokens) is not list or len(tokens)<2 or any(type(x) is not int or x<0 for x in tokens):
            raise ValueError('SUITE_ACTUAL_PROCESSED_CANARY_REQUIRED')
        actual=observe_deployment(self,self.model_runner.model)
        if actual['tp']!=2 or actual['eager'] is not True or actual['max_num_seqs']!=1:
            raise ValueError('SUITE_SERIAL_TP2_DEPLOYMENT_REQUIRED')
        persistent=persistent_factories()
        selected_persistent=set(names)&persistent.keys()
        if selected_persistent:
            census=next((r for r in options['censuses'] if r['rank']==self.rank),None)
            if census is None:raise ValueError('SUITE_RANK_LOCAL_CENSUS_REQUIRED')
            self._v2_example_boundary=dict(dedicated_instance=True,accepting=False,inflight=0)
            self._v2_weight_example_context=dict(census=census,boundary=lambda:dict(self._v2_example_boundary))
            self._v2_canary_rows=[];self._v2_full_trace=True;self._v2_canary_hook=None
            self._blue_kv_variants=[n.removeprefix('external.') for n in selected_persistent
                if n.startswith(('external.row14_','external.row40_'))]
        # All names/factories are resolved before any site/profile is installed.
        from shared_profile_sites import resolve
        descriptors=[(name,resolve(name,persistent)) for name in names]
        profiles={};registrations=[]
        for name,(kind,factory,stage) in descriptors:
            if kind=='persistent':
                region='persistent_kv' if name.startswith(('external.row14_','external.row40_')) else 'persistent_weight'
                registrations.append(register_persistent_site(self,PersistentSite(name,region,factory,
                    factory_sha256(factory),actual),authority=authority,operator='v2-example'))
                continue
            if kind=='external':
                registrations.append(register_external_site(self,ExternalSite(name,factory,factory_sha256(factory),actual,
                    stage=stage,max_generation_tokens=16 if name.startswith('external.row38_') else 4),
                    authority=authority,operator='product-acceptance'))
            if name.startswith('31.'):
                from public_quant31 import configure
                configure(self,dict(mechanism=name))
            profiles[name]=dict(mechanism=name,mode='PRODUCT_ACCEPTANCE_ONLY',canary_prompts=[tokens])
            if kind=='native':
                profiles[name].update(native_library=(options['native_library'],options['native_sha256']),native_source='BLUE_COMBINATION')
        if profiles:configure_product_profiles(self,profiles=profiles,authority=authority,operator='product-acceptance')
        self._suite_mechanisms=tuple(names);self._suite_persistent=selected_persistent;self._suite_configured=True
        proof=None
        if '3.act_fn_output_mantissa3_round' in names:
            from mantissa3_probe import arithmetic_proof
            proof=arithmetic_proof(self.rank)
        return dict(rank=self.rank,pid=os.getpid(),deployment=actual,registrations=registrations,
            mechanisms=names,mantissa3_arithmetic=proof,status='CONFIGURED_NOT_QUALIFIED')
