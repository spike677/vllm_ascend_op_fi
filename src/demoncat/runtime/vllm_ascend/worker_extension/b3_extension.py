"""Additive B.3 candidate extension; mode and authority are fixed at startup."""
import os


class B3Extension:
    def _b3_runtime(self):
        if os.environ.get('DCAT_B3_AUTHORITY')!='dedicated-candidate':
            raise ValueError('B3_STARTUP_AUTHORITY_REQUIRED')
        if not hasattr(self,'_b3_candidate'):
            from fault_injection.b3.runtime import Runtime
            mode=os.environ.get('DCAT_B3_MODE','daily')
            if mode=='acceptance' and os.environ.get('DCAT_B3_ACCEPTANCE_AUTHORITY')!='evidence-only':
                raise ValueError('B3_ACCEPTANCE_AUTHORITY_REQUIRED')
            from fault_injection.b3.role_binding import startup_candidates
            from fault_injection.b3.role_observations import startup_observations
            self._b3_candidate=Runtime(self,mode=mode,role_candidates=startup_candidates(os.environ),
                role_capture=startup_observations(os.environ,getattr(self,'rank',None)))
        return self._b3_candidate

    def demoncat_b3_page(self,action,payload):
        runtime=self._b3_runtime()
        if os.environ.get('DCAT_B3_KV_ENGINE')!='1':raise ValueError('B3_ENGINE_PAGE_AUTHORITY_REQUIRED')
        try:return runtime.page_notice(action,payload)
        except Exception:
            runtime.quarantined=True
            raise

    def demoncat_b3(self,action,payload=None):
        payload=payload or {}
        if action=='group':
            from fault_injection.b3.group import actual_group
            group,_=actual_group(self)
            from fault_injection.b3.control_topology import actual_members
            control=actual_members(self,group)
            return dict(ok=True,rank=group.rank,value=dict(members=list(control),
                data_members=list(group.members),local_rank=group.local_rank))
        runtime=self._b3_runtime()
        try:
            identity=None
            if action in ('enable','clean','rollback_if_owner'):
                from fault_injection.b3.control_contract import validate
                from fault_injection.b3.recipes import recipe
                digest=recipe(payload['name'])[1] if 'name' in payload else runtime.recipe_sha256
                # A peer that never attached may have no active recipe. The
                # original enable name binds rollback to that attempted recipe.
                identity=validate(runtime,payload.get('contract'),digest=digest)
            if action=='bootstrap':value=runtime.bootstrap()
            elif action=='deployment_observation':
                if payload:raise ValueError('B3_READ_ONLY_OBSERVATION_NO_ARGUMENTS')
                from fault_injection.b3.control_topology import deployment_observation
                value=deployment_observation(runtime)
            elif action=='enable':
                if set(payload) not in ({'name','owner','generation','contract'},{'name','owner','generation','contract','target_filter'}):raise ValueError('B3_FIXED_RECIPE_ONLY')
                value=runtime.enable(payload['name'],payload['owner'],payload['generation'],target_filter=payload.get('target_filter'))
            elif action=='clean':value=runtime.clean(payload['owner'],payload['generation'])
            elif action=='rollback_if_owner':
                if runtime.owner!=payload['owner']:
                    value=dict(rank=runtime.rank,unchanged=True,foreign_owner=runtime.owner is not None,
                               recovery_required=runtime.quarantined,audit=runtime.audit())
                else:value=runtime.clean(payload['owner'],payload['generation'])
            elif action=='quarantine':
                runtime.quarantined=True;runtime.failure=runtime.failure or payload['reason'];value=runtime.audit()
            elif action=='role_bindings':
                if set(payload)!={'name'}:raise ValueError('B3_ROLE_BINDINGS_PAYLOAD')
                value=runtime.role_bindings(payload['name'])
            elif action=='request_state_reset':
                from fault_injection.b3.state_reset_dispatch import reset
                value=reset(runtime,payload)
            elif action=='status':value=runtime.status()
            elif action=='audit':value=runtime.audit()
            elif action=='evidence':value=runtime.evidence(payload.get('request_id'))
            elif action=='frames':
                if set(payload)!={'cursor','limit'} or runtime.frame_evidence is None:
                    raise ValueError('B3_FRAME_EVIDENCE_NOT_AVAILABLE')
                value=runtime.frame_evidence.page(**payload)
            elif action=='acceptance_trace':
                if runtime.acceptance_trace is None:
                    raise ValueError('B3_ACCEPTANCE_TRACE_NOT_AVAILABLE')
                if set(payload)=={'cursor','limit'}:
                    cursor=payload['cursor']
                elif set(payload)=={'cursors','limit'}:
                    cursors=payload['cursors']
                    from fault_injection.b3.control_topology import control_members
                    if (not isinstance(cursors,dict) or set(cursors)!={str(r) for r in control_members(runtime)} or
                            any(type(c) is not int or c<0 for c in cursors.values())):
                        raise ValueError('B3_ACCEPTANCE_TRACE_GROUP_CURSORS')
                    cursor=cursors[str(runtime.rank)]
                else:raise ValueError('B3_ACCEPTANCE_TRACE_FIELDS')
                value=runtime.acceptance_trace.page(cursor=cursor,limit=payload['limit'])
            elif action=='score':
                if set(payload)!={'request_id','position','token_id'}:raise ValueError('B3_SCORE_FIXED_FIELDS_REQUIRED')
                value=runtime.score(**payload)
            elif action=='measurement':
                if set(payload)!={'enabled'} or type(payload['enabled']) is not bool:raise ValueError('B3_MEASUREMENT_BOOLEAN_REQUIRED')
                runtime.measurement=payload['enabled'];runtime.logits.clear()
                value=dict(rank=runtime.rank,measurement=runtime.measurement)
            else:raise ValueError('B3_UNKNOWN_CONTROL')
            return dict(ok=True,rank=runtime.rank,value=value,**({'contract':identity} if identity else {}))
        except Exception as error:
            if action=='clean':runtime.quarantined=True
            return dict(ok=False,rank=runtime.rank,code=str(error),type=type(error).__name__,audit=runtime.audit())
