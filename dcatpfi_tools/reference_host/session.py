"""Authenticated control views; clean never calls list/query first."""
from demoncat.runtime.vllm_ascend.worker_extension.product_cli import TrustedProductSession
from .clients import SnapshotLimit
from .control import short,LIMIT
from .evidence import encoded

class ReferenceSession(TrustedProductSession):
    def __init__(self,clients,*,authorize_operator,capability_cache=None):
        super().__init__(clients,authorize_operator=authorize_operator)
        self.capability_cache=capability_cache
    def dispatch(self,request,*,principal):
        action=request.get('action') if isinstance(request,dict) else None
        if action=='list' and self.capability_cache is not None:
            from types import SimpleNamespace
            from demoncat.runtime.vllm_ascend.worker_extension.product_cli import choices_from_clients
            result=dict(schema='demoncat.product.cli.v1')
            try:
                with self.lock:
                    if set(request)!={'schema','action'} or request['schema']!=result['schema']:
                        raise ValueError('PRODUCT_CLI_REQUEST_SCHEMA_INVALID')
                    if self.authorize_operator(principal,'product_cli.list') is not True:
                        raise PermissionError('DEPLOYMENT_OPERATOR_NOT_AUTHORIZED')
                    views={n:SimpleNamespace(capabilities=lambda n=n,c=c:self.capability_cache.get(n,c.capabilities)) for n,c in self.clients.items()}
                    result.update(exit_code=0,candidates=choices_from_clients(views))
            except (ValueError,PermissionError) as error:result.update(exit_code=4,error=short(error,2048))
            except Exception as error:result.update(exit_code=5,error=short(error,2048))
            return result
        if action not in ('status','disable'):return super().dispatch(request,principal=principal)
        result=dict(schema='demoncat.product.cli.v1')
        try:
            if (request.get('schema')!=result['schema'] or set(request)-{'schema','action','mechanism'}
                or self.authorize_operator(principal,'product_cli.'+action) is not True):
                raise PermissionError('PRODUCT_CLI_REQUEST_OR_OPERATOR_INVALID')
            # Query is a cached host view and does not wait for the backend lock.
            client=self.active
            if client is None:raise ValueError('PRODUCT_SESSION_NOT_ACTIVE')
            if request.get('mechanism',client.config.mechanism)!=client.config.mechanism:
                raise ValueError('ACTIVE_MECHANISM_UNPROVEN_OR_MISMATCH')
            if action=='status':
                from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import AUTO, MEASURED
                if getattr(client,'recovery_protocol',AUTO)==MEASURED:client.poll()
                value=client.query_view() if hasattr(client,'query_view') else client.status()
                result.update(exit_code=0,mechanism=client.config.mechanism,result=value)
            else:
                with self.lock:
                    if (not client.bound and not client.enabled and (client.recovery or {}).get('restored') is True
                        and not (client.model_failure or {}).get('recovery_required') and client.control.archive):
                        detached=dict(status='PRODUCT_ALREADY_DETACHED',recovery=client.recovery,evidence_archive=client.control.archive)
                    else:
                        client.disable();detached=client.detach()
                    self.active=None
                    result.update(exit_code=0,recovery=client.status(),detach=detached)
        except (ValueError,PermissionError) as error:result.update(exit_code=4,error=short(error,2048))
        except Exception as error:
            result.update(exit_code=5,error=short(error,2048),recovery_required=bool(self.active and (self.active.model_failure or {}).get('recovery_required')),
                clean_available=isinstance(error,SnapshotLimit))
        if len(encoded(result))>=LIMIT:return dict(schema=result['schema'],exit_code=5,error='REFERENCE_CONTROL_BOUND_EXCEEDED',clean_available=True)
        return result
