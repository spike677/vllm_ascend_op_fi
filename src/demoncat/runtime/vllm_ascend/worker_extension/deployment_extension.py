"""Stable installed extension; deployment trust is initialized locally, not by RPC."""
from .qwen38.extension import Qwen38PersistentExtension


def initialize_deployment(worker, *, source, authorize_operator, operator,
                          persistent_operator=None, registry=None, observe_host=None):
    """Local load-model hook API. Never expose this function as a Worker RPC."""
    from .deployment_authorization import configure_deployment_acceptance
    from .qwen38.bootstrap import bind, idle
    authority=configure_deployment_acceptance(worker,source=source,authorize_operator=authorize_operator)
    if registry is not None:
        from .formal_registration import install
        install(worker,authority=authority,operator=operator,observe_host=observe_host,**registry)
    bind(worker,authority=authority,product_operator=operator,
         persistent_operator=persistent_operator or operator)
    return idle(worker)


class DemonCATWorkerExtension(Qwen38PersistentExtension):
    """Qwen3.8 product/census/KV interfaces, with optional measurement loaded lazily."""
    def demoncat_deployment_control(self, action, payload, operator):
        try:return deployment_control(self,action,payload,operator)
        except Exception as error:
            return dict(status='REFUSED',rank=getattr(self,'rank',None),
                        error_type=type(error).__name__,reason=str(error))

    def dcatpfi_effect_control(self, *, operator, owner, action, options=None):
        try:
            from dcatpfi_effect.worker import control
            return dict(ok=True,result=control(self,operator=operator,owner=owner,action=action,options=options))
        except Exception as error:
            return dict(ok=False,rank=self.rank,owner=owner,
                        error=dict(type=type(error).__name__,code=str(error)))


def deployment_control(self, action, payload, operator):
    from .qwen38.bootstrap import authorized, configure, control
    authorized(self,operator,action)
    if action=='configure':return configure(self,payload,operator=operator)
    if action=='formal_audit':
        if payload:raise ValueError('FORMAL_AUDIT_NO_OPTIONS')
        from .formal_registration import state
        from .deployment_acceptance import _BLUE
        current=state(self)
        return dict(rank=self.rank,permit_present=hasattr(self,_BLUE),
                    registry_sha256=current.sha256 if current else None,
                    mode='PRODUCT_REGISTERED' if current else None)
    if action in ('capture_start','capture_stop'):
        from .deployment_capture import control as capture
        return capture(self,action,payload)
    return control(self,action,payload,operator=operator)

