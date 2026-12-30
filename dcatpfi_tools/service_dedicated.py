"""Native control of all Workers in an exclusive single-host validation instance.

No EngineCore replacement. Every engine phase uses one call_utility_all_async.
A reply timeout is terminal for this process generation, even after local resume.
"""
import asyncio
import os
from fault_injection.b3.bindings.config import settings
from fault_injection.b3.bindings.adapters import linear_release
from fault_injection.b3.bindings.topology import pcp_declared
from fault_injection.b3.bindings.topology import native_ep, joint_routes, pin as pin_layout
from pathlib import Path
import secrets
import time

from .service_control import Controller, source_notices, routing_recipe
from .service_dedicated_gate import (Middleware, PairGate, bind_ingress, declared_middlewares,
                                     check_registrations, lease,
                                     read_record, registered_apis, save)
from .service_dedicated_worker import (
    check_paired_mode, checked_replica, paired_layout, v41, environment, single_engine, single_head, combined,
    scope, rehearsal, producers, grouped, projection_adapter, v41_queries, snapshot_task,
    w13_trial, ep_w13, ep_inputs, ep_packets, ep_routes, dp_queries, ep_layers, dp_scales, dp_layers,
    dp_persistent, ep_resident, dp_text, local_adapter, replay, local_family, selected_service, selected_route,
)
from . import service_dedicated_single as single
from .service_replicas import ReplicaDiscovery, merge_views, ordered_workers, require, frontend
from .service_replica_target import visual_target
from .service_socket import LocalControl
from fault_injection.b3.service_admission import permit
from fault_injection.b3.service_catalogue import TP_NAME, ADDRESS_NAME


def verified_stack():
    import vllm
    from vllm.v1.engine.core import EngineCoreProc
    from . import service_native
    require(service_native._registered is None and not hasattr(EngineCoreProc,'dcat_service_boundary'),
            'ENGINE_PATCH')
    from types import SimpleNamespace
    from fault_injection.b3.service_qsa_input import observe_source
    evidence={}
    for name,expected in (single.STACK if v41() else STACK).items():
        try:
            path=Path(vllm.__file__).resolve().parent/name
        except (AttributeError,OSError,TypeError,ValueError):
            path=None
        observe_source(SimpleNamespace(__file__=path),name,(expected,),evidence)
    return evidence['measured']


def scheduler_interface(core,client,*,legacy=False):
    """Check the positional protocol used by transition, without sending an RPC.

    This checks the installed interface only. Discovery and every operation
    still need all actual engine/Worker replies, including reset and release.
    """
    import inspect
    require(not hasattr(core,'dcat_service_boundary'),'ENGINE_PATCH')
    utility=getattr(client,'call_utility_all_async',None)
    require(callable(utility),'ALL_ENGINE_RPC')
    # The first field is the RPC name. No local option may swallow an
    # argument intended for the remote endpoint. Discovery awaits the result.
    try:
        transport=inspect.signature(utility)
        sentinel=object()
        call=transport.bind('collective_rpc',sentinel)
    except (TypeError,ValueError) as exc:
        raise ValueError('ALL_ENGINE_RPC_ARGUMENTS') from exc
    require(call.arguments.get('method')=='collective_rpc' and any(
            p.kind==inspect.Parameter.VAR_POSITIONAL and call.arguments.get(key)==(sentinel,)
            for key,p in transport.parameters.items()),'ALL_ENGINE_RPC_ARGUMENTS')
    for method,fields in (
            ('collective_rpc',('method','timeout','args','kwargs')),
            ('is_scheduler_paused',()),('is_running',()),('has_work',()),
            ('pause_scheduler' if legacy else 'pause_generation',('mode','clear_cache')),
            ('reset_prefix_cache',('reset_running_requests','reset_connector')),
            ('reset_encoder_cache',()),('resume_scheduler',())):
        # e.g. a reversed pause signature must not turn 'wait' into clear_cache.
        args=tuple(object() for _ in fields)
        try:
            transport.bind(method,*args)
            bound=inspect.signature(getattr(core,method,None)).bind(None,*args)
        except (TypeError,ValueError) as exc:
            raise ValueError('SCHEDULER_INTERFACE_'+method) from exc
        require(all(bound.arguments.get(k) is value for k,value in zip(fields,args)),
                'SCHEDULER_ARGUMENTS_'+method)
    return 'v41.wait-all.1' if legacy else 'q4.wait-all.1'


async def reset_caches(call, ev, *, prefix, single):
    # Disabled is a positive census result. Missing or ambiguous is not.
    if prefix is True:
        require(all(v is True for v in await call('reset_prefix_cache',False,False)),'PARTIAL_PREFIX')
    else:
        require(prefix is False and (single or settings() or joint_routes() or linear_release()
                                     or native_ep()),'UNKNOWN_PREFIX')
        ev['prefix_disabled']=True
    require(all(v is None for v in await call('reset_encoder_cache')),'PARTIAL_ENCODER')


def validate(args):
    require(type(args.port) is int and 0 < args.port < 65536, 'SERVICE_PORT')
    pair=paired_layout()
    if pair:
        # This is an opt-in private test process. Keep the existing loopback,
        # exclusive ingress, middleware and stack checks below.
        check_paired_mode()
        require(scope() and os.environ.get('DCAT_SERVICE_PROFILE')==pair[0]
                and args.tensor_parallel_size==pair[1] and single.single_api_arg(args)
                and args.data_parallel_size==args.data_parallel_size_local==2
                and args.pipeline_parallel_size==1 and args.load_format!='dummy', 'DECLARED_PAIR')
    elif settings():
        require(all(type(x) is int and x > 0 for x in (args.tensor_parallel_size,args.data_parallel_size))
                and getattr(args,'pipeline_parallel_size',1) == 1 and single.single_api_arg(args)
                and getattr(args,'data_parallel_size_local',None) in (None,args.data_parallel_size),
                'NATIVE_LAYOUT')
    elif single.q4_tp():
        require(args.tensor_parallel_size==2 and args.data_parallel_size==1
                and args.load_format!='dummy' and single.single_api_arg(args)
                and (settings() or scope() in ((TP_NAME,),(ADDRESS_NAME,)) or single_head() or rehearsal() or producers()), 'Q4_TP_LAYOUT')
    elif single_engine():
        require(args.tensor_parallel_size==2 and args.data_parallel_size==1
                and args.load_format=='dummy'
                and single.single_api_arg(args),'SINGLE_LAYOUT')
    else:
        require(args.tensor_parallel_size==1
                and args.data_parallel_size==args.data_parallel_size_local==2,'PAIR_LAYOUT')
    if not settings() and (dp_text() or selected_service() is not None):
        require(single.single_api_arg(args) and args.load_format!='dummy','TEXT_DEDICATED_ONLY')
    declared_middlewares(args,pair)
    require((settings() or args.host=='127.0.0.1') and args.enforce_eager and
            args.worker_extension_cls in (
                'demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension',
                'dcatpfi_tools.service_dedicated_worker.DedicatedWorker',
                'dcatpfi_tools.effect_worker.EffectWorker')
            and (type(args.enable_expert_parallel) is bool if settings() else
                 args.enable_expert_parallel is single.ep_enabled(args.enable_expert_parallel, single.q4_tp()))
            and not any(getattr(args,n,False) for n in (
                'enable_elastic_ep','enable_fault_tolerance','enable_dbo',
                'data_parallel_external_lb','data_parallel_hybrid_lb','uds','enable_lora')),
            'PRIVATE_LOCAL_PAIR')
    return verified_stack()


def require_idle(row):
    require(row['idle_audit'] is row['restored'] is row['bytes_verified'] is True
            and all(type(row[k]) is int and row[k]==0 for k in ('hooks','owners','bindings','leases')),
            'IDLE_AUDIT')


class RestartPending(RuntimeError):
    """Terminal for this dedicated generation. Never a request to reboot here."""


def require_releasable(record):
    """Terminal replies never permit a scheduler resume or reopening ingress."""
    if (record.get('restart_required') is True or record.get('outcome')=='restart_required'
            or record.get('code')=='RESTART_REQUIRED'):
        raise RestartPending('RESTART_REQUIRED')
    require(record.get('restart_required',False) is False,'RECOVERY_UNKNOWN')
    require(record.get('recovery_required',False) is False
            and record.get('partial_write',False) is False, 'RECOVERY_UNRESOLVED')


def check_recovery_group(rows, groups, boots, stage, evidence):
    """Record *all* terminal responses before raising, without another RPC.

    Use the verified service/TP order. This is a diagnostic only, never a
    release ticket. A restart indication from one worker cannot establish
    that all affected hooks have stopped, or hide a peer's partial write.
    """
    members=[(engine,r) for engine,group in enumerate(groups) for r in group]
    require(len(rows)==len(members) and members,'RECOVERY_MEMBER_COUNT')
    pending=[]
    for (engine,rank),row in zip(members,rows,strict=True):
        # The transport has already checked group membership. Some single
        # engine status calls do not repeat the engine number.
        require(type(row) is dict and all(type(row.get(k,v)) is type(v) and row.get(k,v)==v
                for k,v in (('rank',rank),('engine',engine),('boot',boots[str(rank)]))),
                'RECOVERY_MEMBER_DRIFT')
        try:
            require_releasable(row)
        except (RestartPending,ValueError) as exc:
            flags=('restart_required','recovery_required','partial_write')
            pending.append(dict(engine=engine,rank=rank,boot=boots[str(rank)],
                                restart=isinstance(exc,RestartPending),
                                partial=row.get('partial_write') is True,
                                unresolved=row.get('recovery_required') is True,
                                invalid=[k for k in flags if k in row and type(row[k]) is not bool],
                                reason=str(exc)))
    if pending:
        evidence['recovery_hold']=dict(stage=stage,operation=evidence['operation'],
                verified_members=[r for _,r in members],affected=pending,
                stop_proven=False,recovery_proven=False,release_allowed=False)
        if any(r['restart'] for r in pending):
            raise RestartPending('RESTART_REQUIRED')
        raise ValueError(pending[0]['reason'])


async def drain_native(gate, call, method, *, timeout=90):
    """The wait reply is a DP-wide idle barrier. Never cancel its ZMQ future.

    A DP core refuses resume while its collective vote is pending. Retain sole
    ownership until the late reply and resume, without touching any Worker.
    """
    async def undo():
        require(all(x is None for x in await call('resume_scheduler')), 'BUSY_RESUME')
        require(all(x is False for x in await call('is_scheduler_paused')), 'BUSY_PAUSED')

    pending = asyncio.create_task(call(method, 'wait', False))
    try:
        result = await asyncio.wait_for(asyncio.shield(pending), timeout)
    except asyncio.TimeoutError:
        if pending.done():
            if not pending.cancelled() and not isinstance(pending.exception(), asyncio.TimeoutError):
                pending.result()
            await undo()
        else:
            async def release():
                try:
                    try:
                        await pending
                    except asyncio.TimeoutError:
                        pass
                    await undo()
                except Exception as error:
                    gate.abort(error)
                finally:
                    gate.draining = None
            gate.draining = asyncio.create_task(release())
        return False
    require(all(x is None for x in result), 'WAIT_UNPROVEN')
    return True


def release_decision(ctx, name, decision, evidence, current, marker):
    """Only a verified transition of the exact held operation can restore ingress."""
    require_releasable(decision)
    key = [ctx.service,ctx.owner,ctx.generation,name]
    outcome = decision['outcome']
    armed = ctx.action=='enable' and outcome=='applied'
    require(outcome=='applied' or (ctx.action=='enable' and outcome in ('no_write','rolled_back')),
            'RELEASE_OUTCOME')
    require(type(decision['exit_code']) is int and decision['exit_code']==(0 if outcome=='applied' else 4)
            and decision['recovery_proven'] is (not armed) and decision['active_key']==current
            and (current['key']==key if armed else current is None),'RELEASE_RECOVERY')
    require(marker['operation']==evidence['operation'] and marker['stage']=='verify'
            and marker['service']==ctx.service and marker['action']==ctx.action and marker['key']==key,
            'RELEASE_OWNER')
    require(decision['ranks']==evidence['verify']
            and tuple(r['rank'] for r in decision['ranks'])==ctx.ranks,'RELEASE_MEMBERS')
    for r in decision['ranks']:
        require_releasable(r)
        require(r['operation']==marker['operation'] and r['stage']=='verify'
                and r['ok'] is r['synchronized'] is True and r['binding']==(key if armed else None),
                'RELEASE_WORKER')


def stack_clean_response(reply, *, members=None):
    """Use a reference only on a successful stack clean exceeding the socket budget."""
    import json
    from .service_socket import MAX_RESPONSE
    from fault_injection.b3.service_expert_layers import reference_clean
    if (reply.get('exit_code') != 0 or reply.get('recovery_proven') is not True or
            reply.get('outcome') != 'applied' or
            len(json.dumps(reply, allow_nan=False, separators=(',', ':'))) + 1 <= MAX_RESPONSE):
        return reply
    # Keep the original socket limit and failure behavior if proof is incomplete.
    try:
        if 'combined' in reply['evidence']:
            from .service_combined import compact
            return dict(reply, evidence=compact(reply['evidence'], members))
        return dict(reply, evidence=reference_clean(reply['evidence'],members=members))
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        return reply


class PairedControl:
    # Keep CLI status, selection, generation, owner and compare-and-clean semantics identical.
    async def command(self,action,payload):
        if action == 'effect':
            from .effects.control import effect_command
            async with self.lock:
                if getattr(self.gate,'draining',None) is not None:
                    from .service_control import reject
                    return reject('SERVICE_TRAFFIC_BUSY')
                return await effect_command(self, payload)
        require(getattr(self,'pair',None)==paired_layout(),'DEDICATED_LAYOUT_DRIFT')
        require(self.rehearsal==rehearsal(),'DEDICATED_TASK_DRIFT')
        require(getattr(self,'producers',False)==producers(),'DEDICATED_TASK_DRIFT')
        require(getattr(self,'grouped',False)==grouped(),'DEDICATED_GROUP_DRIFT')
        require(getattr(self,'routed_inputs',False)==ep_inputs(),'DEDICATED_EP_TASK_DRIFT')
        if replay() in ('q4-grouped-reference','v41-shared-reference') and action!='status':
            from .service_control import reject
            return reject('REFERENCE_ONLY')
        require(getattr(self,'replicated_snapshots',False)==(dp_persistent() or dp_scales())
                and getattr(self,'weight_layers',None)==dp_layers(),'DP_SNAPSHOT_TASK_DRIFT')
        require(getattr(self,'replicated_queries',False)==dp_queries(),'DP_QUERY_TASK_DRIFT')
        require(getattr(self,'replicated_text',False)==dp_text() and
                (not dp_text() or self.local_task==replay()),
                'DP_TEXT_TASK_DRIFT')
        require(getattr(self,'ep_layers',False)==ep_layers(),'DEDICATED_LAYER_DRIFT')
        require(getattr(self,'resident',False)==ep_resident(),'EP_RESIDENT_DRIFT')
        if getattr(self,'recheck_reference',None) is not None and action!='status':
            from .service_control import reject
            return reject('EP_REBIND_READ_ONLY')
        if ep_resident():
            from .service_ep_resident import FILTER
            require(self.pair==('q4',2) and scope()==self.resident_names,'EP_RESIDENT_CONTROL')
            if action=='enable' and (type(payload) is not dict or payload.get('target_filter')!=FILTER):
                from .service_control import reject
                return reject('EXPLICIT_RESTART_SCOPE_REQUIRED',required_filter=FILTER)
        require(getattr(self,'ep_temporary',False)==ep_packets(),'EP_INPUT_DRIFT')
        require(getattr(self,'ep_routing',False)==ep_routes(),'EP_ROUTE_DRIFT')
        require(getattr(self,'ep_snapshots',False)==ep_w13(),'DEDICATED_EP_DRIFT')
        if hasattr(self,'snapshot_names'):
            require(self.snapshot_names==(tuple(scope()) if snapshot_task() else ()),'DEDICATED_SNAPSHOT_DRIFT')
        if producers():
            require(v41_queries() is getattr(self,'v41',False),'QUERY_PROFILE_DRIFT')
        require(getattr(self,'combined',False)==combined()
                and (not combined() or self._combined_scope == scope()),'COMBINED_TASK_DRIFT')
        if combined() and action=='enable':
            # A filtered command must never acquire the union's permission.
            if type(payload) is not dict or 'target_filter' in payload:
                from .service_control import reject
                return reject('COMBINED_PARTIAL_SELECTION')
        elif producers() and action=='enable':
            impl=projection_adapter()
            FILTER=impl.W13_FILTER if w13_trial() else impl.EP_FILTER if ep_packets() and not (ep_layers() or ep_routes()) else impl.FILTER
            if dp_persistent() and type(payload) is dict and payload.get('name') in impl.WEIGHTS:
                FILTER=impl.weight_filter(self.weight_layers)
            from fault_injection.b3.service_catalogue import SCALE_PREDECESSOR
            if (type(payload) is dict and payload.get('name')==SCALE_PREDECESSOR
                    and 'target_filter' not in payload and SCALE_PREDECESSOR in scope()):
                payload=dict(payload,target_filter=FILTER)
            if type(payload) is not dict or payload.get('target_filter')!=FILTER:
                from .service_control import reject
                summary=getattr(self,'combined_startup',None)
                if (summary and type(payload) is dict and 'target_filter' not in payload
                        and payload.get('name')==summary['name']):
                    # The caller asked for the default. Never silently run the
                    # local fixture as a substitute for all producer edges.
                    return reject(summary['reason'],combined_startup=summary)
                return reject('EXPLICIT_SHARED_SCOPE_REQUIRED' if v41_queries() and
                              projection_adapter().ProducerBinding.replica_field=='down_scale_sha256' else
                              'EXPLICIT_EXPERT_SCOPE_REQUIRED' if grouped() or ep_inputs() else
                              'EXPLICIT_QUERY_SCOPE_REQUIRED' if v41_queries() else 'EXPLICIT_QSA_SCOPE_REQUIRED',
                              required_filter=FILTER)
        if self.rehearsal:
            from .service_reload_control import command as reference
            return await reference(self,action,payload)
        if action=='enable':
            from fault_injection.b3.service_model_manifest import service
            service(check_request=True)
        active=(getattr(self,'current',None) or {}).get('name')
        text_active=local_family(active) or routing_recipe(self,active)
        reply=await Controller.command(self,action,payload)
        if getattr(self,'model_release',None):
            reply['model_release']=self.model_release
        if (action=='enable' and combined() and type(payload) is dict
                and payload.get('name') in getattr(self,'combined_by_name',scope())
                and getattr(self,'combined_startup',None)):
            summary = getattr(self,'combined_by_name',{}).get(payload['name'], self.combined_startup)
            if summary['name'] == payload['name']:
                reply['combined_startup'] = summary
        if action=='clean' and getattr(self,'ep_layers',False) and not text_active:
            return stack_clean_response(reply,members=self.members if getattr(self,'pair',None) else None)
        return reply

    async def inspect(self,action,payload):
        # Controller.command serializes operations, including this complete read.
        if action!='status' or not self.current:
            reply=await Controller.inspect(self,action,payload)
            by_name = getattr(self,'combined_by_name',{})
            summary = (by_name.get(payload.get('name')) if by_name and action == 'inspect'
                       else getattr(self,'combined_startup',None))
            if action == 'list' and len(by_name) > 1:
                reply['combined_by_name'] = by_name
            if summary and (action=='list' or action=='inspect' and payload.get('name')==summary['name']):
                reply['combined_startup']=summary
            return reply
        samples=(getattr(self,'ep_temporary',False) or getattr(self,'ep_snapshots',False)) and not local_family(self.current.get('name'))
        if samples and _projection(self,self.current.get('name')):
            samples='expert' in self._active_plan.roles
        if samples:
            self._ep_samples=[]
        if getattr(self,'resident',False):
            self._resident_query={}
        try:
            reply=await Controller.inspect(self,action,payload)
            if getattr(self,'_resident_query',None):
                reply.update(self._resident_query)
            if samples:
                reply['ep_status_samples']=self._ep_samples
            if _projection(self,self.current.get('name')):
                reply['combined']=self._combined_summary
            # Count completed HTTP responses since this activation, not TP
            # copies, submitted requests, tokens or scheduler iterations.
            origin=getattr(self,'completed_at_enable',None)
            current=getattr(self.gate,'completed',None)
            known=type(origin) is int and type(current) is int and 0<=origin<=current
            for row in reply['ranks']:
                row['value'].update(request_count=current-origin if known else None,
                    request_count_source='api_completed_since_enable' if known else 'unknown')
            return reply
        except Exception as exc:
            if not (getattr(self,'ep_routing',False) or getattr(self,'resident',False)
                    or getattr(self,'combined',False)):
                raise
            # A missing rank or uncertain binding is not an aborted observer
            # step. Keep this generation closed. Do not repeat the status RPC.
            self.failure=dict(exit_code=5,code=str(exc)[:256],status_unknown=True,
                              service=self.service, recovery_required=True,
                              traffic_released=False, qualification_granted=False,
                              recovery_proven=False, ep_status_samples=getattr(self,'_ep_samples',None),
                              route_status=getattr(self,'_route_status',[]))
            self.gate.abort(exc)
            return self.failure
        finally:
            if samples:
                self._ep_samples=None
            if getattr(self,'resident',False):
                self._resident_query=None
                self._route_status=None

    async def _sample_ep(self,rows):
        """Re-observe every Worker on a clean one-step skew. Never retry the transition."""
        from fault_injection.b3.environment import fingerprint
        previous=None
        routing=routing_recipe(self,self.current.get('name'))
        if len(self.members)==2:
            engines=(0,1)
        else:
            tp=self.owners.tp
            require(len(tp)==2 and tuple(rank for team in tp for rank in team)==tuple(self.members)
                    and len(set(self.members))==len(self.members) and all(len(t)==2 for t in tp)
                    and (self.ep_routing or getattr(self,'ep_layers',False)
                         and self.pair==('q4',2)),'EP_STATUS_GROUP')
            engines=tuple(e for e,team in enumerate(tp) for _ in team)
        for sample in range(3):
            if routing:
                self._route_status=[]
                for item in rows:
                    report=item.get('report') or {}
                    self._route_status.append(dict(rank=item.get('rank'),boot=item.get('boot'),
                        engine=item.get('engine'),records=len(report.get('records') or ()),
                        **{k:report.get(k) for k in ('steps','completed_steps','pending_join','pins',
                            'first_failure','route_failure','open_step','recovery_required')}))
            require(len(rows)==len(self.members) and len(self.held)==len(self.members),
                    'EP_STATUS_GROUP')
            current=[]
            steps=[]
            for i,(row,rank,boot,held) in enumerate(zip(rows,self.members,self.owners.boots,self.held,strict=True)):
                r=row['report']
                if _projection(self,self.current.get('name')):
                    require(r['key']==self.current['key'] and r['operation']==held['operation']
                            and r['rank']==rank and r['boot']==boot, 'COMBINED_STATUS_OWNER')
                    r=r['branches']['expert']
                    held=dict(held,unmodified=held['branches']['expert']['unmodified'])
                require(row['ok'] is True and row['rank']==rank and row['boot']==boot
                        and row['binding']==self.current['key'] and row['synchronized'] is True
                        and row['run']==self.service and type(row['engine']) is int
                        and row['engine']==engines[i] and row['stage']=='status'
                        and r['ticket']==held['unmodified']['ticket']
                        and r['placement']==self.layout.identity, 'EP_STATUS_OWNER')
                if self.ep_temporary:
                    require(r['epoch']==fingerprint([self.current['key'],held['operation'],
                                                    self.layout.identity]),'EP_STATUS_EPOCH')
                n=r['steps']
                done=r['completed_steps']
                # An explicit, closed temporary route failure is a reportable
                # failed step, never a successful record. Keep compare-and-clean
                # available to the same owner. No other incomplete state qualifies.
                failure=r.get('route_failure')
                stopped=(routing and isinstance(failure,dict)
                         and type(n) is type(done) is int and done>=0 and n==done+1
                         and failure.get('step')==n and failure.get('forward_returned') is True
                         and failure.get('inactive') is True and r['recovery_required'] is False
                         and not r['rejected'] and bool(r['first_failure'])
                         and r['attempts']==dict(attempts=1,hits=0,consumed=0,skips=0,failed=1))
                from fault_injection.b3.service_expert_join import sample_count
                require(type(n) is type(done) is int and len(r['records'])==sample_count(r)
                        and (stopped or (n==done and failure is None))
                        and r['pending_join'] is True and r['open_step'] is False
                        and r['idle'] is False and r['pins']>0, 'EP_STATUS_INCOMPLETE')
                if previous is not None:
                    old=previous[i]
                    require(n>=old['steps'] and r['records'][:len(old['records'])]==old['records']
                            and (n!=old['steps'] or r.get('stream')==old.get('stream'))
                            and r['pins']==old['pins'],
                            'EP_STATUS_DRIFT')
                steps.append(n)
                current.append(r)
            self._ep_samples.append(steps)
            if len(set(steps))==1 or any(r['first_failure'] is not None or r['recovery_required']
                                        or r['rejected'] or r['attempts']['failed'] for r in current):
                return rows
            require(max(steps)-min(steps)==1 and sample<2,'EP_STATUS_SKEW')
            previous=current
            rows=await self.d.rpc('status')
        raise AssertionError('EP_STATUS_UNREACHABLE')

    environment=Controller.environment
    metadata=Controller.metadata

    def __init__(self,gate,census):
        self.rehearsal=rehearsal()
        self.producers=producers()
        self.grouped=grouped()
        self.routed_inputs=ep_inputs()
        self.ep_snapshots=ep_w13()
        self.ep_temporary=ep_packets()
        self.ep_routing=ep_routes()
        self.route_axis=projection_adapter().ROUTE_AXIS if self.ep_routing else None
        self.ep_layers=ep_layers()
        self.combined=combined()
        self._combined_scope=scope() if self.combined else ()
        if self.combined:
            from .service_combined import names as projection_names
            self.projection_names=frozenset(projection_names())
            self.route_names=frozenset(n for n in self._combined_scope if selected_route(n))
            if self.route_names:
                require(not self.route_names & self.projection_names, 'EP_ROUTE_CONFLICT')
                self.route_axis=projection_adapter().ROUTE_AXIS
        from .service_resident_recheck import declared
        self.recheck_reference=declared()
        self.resident=ep_resident()
        require(self.resident or self.recheck_reference is None,'EP_REBIND_TASK')
        self.resident_names=scope() if self.resident else ()
        self.replicated_queries=dp_queries()
        self.replicated_text=dp_text()
        self.local_task=replay() if self.replicated_text else None
        self.replicated_snapshots=dp_persistent() or dp_scales()
        self.snapshot_names=tuple(scope()) if snapshot_task() else ()
        self.weight_layers=dp_layers()
        self.held=None
        self.column_commit=None
        self.gate, self.census, self.d = gate,census,gate.local
        self.members,self.identity,self.boots=self.d.members,self.d.identity,self.d.boots
        from fault_injection.b3.service_model_manifest import check_members
        self.model_release = check_members(self.identity)
        self.service,self.prefix=census['run'],census['prefix']
        self.lock,self.timeout=asyncio.Lock(),150
        self.current=self.failure=self.pinned=None
        self.completed=self.generation=0
        self.completed_at_enable=None
        registered_apis(self.d.front,census)
        self.single=isinstance(self.d,single.SingleDiscovery)
        self.pair=paired_layout()
        if settings() and not self.single:
            from fault_injection.b3.service_snapshot_ownership import Owners
            self.owners=Owners.bind(census,self.identity)
            self.groups=self.owners.tp
            self.v41=v41()
            require(gate.index==0 and self.members==self.owners.members and
                    self.d.groups==census['tp'] and not self.pair,'NATIVE_CONTROL_GROUP')
            return
        if self.replicated_text or self.combined:
            require(not self.single and census['apis']==[0] and census['api_count']==1
                    and self.d.front['api_count']==1,'TEXT_SINGLE_API')
        if self.pair:
            from fault_injection.b3.service_snapshot_ownership import Owners
            from .service_replicas import capture_id
            front=self.d.front
            require(not self.single and gate.index==front['api_index']==0 and scope()
                    and front['api_count']==1 and census['development_only'] is False
                    and self.pair==(census['profile'],census['width'])==(front['profile'],front['width'])
                    and self.service==front['run'] and front['port']==census['port']
                    and census['operation']==capture_id(front,'startup')
                    and front['lb']==census['lb']=='internal'
                    and len(front['engines'])==2 and set(front['engines'])=={0,1}
                    and self.d.groups==census['tp'] and self.prefix is True,
                    'PAIRED_CONTROLLER_LAYOUT')
            self.owners=Owners.bind(census,self.identity)
            self.groups=self.owners.tp
            require(self.members==self.owners.members
                    and self.boots=={str(r):b for r,b in zip(self.members,self.owners.boots,strict=True)},
                    'PAIRED_CONTROLLER_BOOT')
            for identity in self.identity:
                checked_replica(identity,self.pair)
                require(identity['async_scheduling'] is census['async_scheduling'], 'PAIRED_SCHEDULER')
            self.v41=self.pair[0]=='v41'
            self._describe_combination()
            return
        self.v41=self.single and census['profile']=='v41'
        if self.single:
            q4=single.q4_tp()
            require(gate.index==0 and census['apis']==[0] and (settings() or census['api_count']==1)
                    and census['tp']=={0:list(self.members)} and (not settings() or len(self.members)==self.d.front['width']) and census['ep']==(self.identity[0]['ep'] if settings() else None if q4 else [0,1])
                    and census['profile']==('q4' if q4 else 'v41') and census['width']==len(self.members)
                    and census['development_only'] is True and self.d.front['engines']==(0,)
                    and (settings() or self.prefix is q4 and census['async_scheduling'] is q4)
                    and all(x['runtime']['dp']==1 and (x['capacity'] > 0 if settings() else
                            x['capacity']==single.trial_capacity(q4)) for x in self.identity),
                    'UNSUPPORTED_SINGLE_TOPOLOGY')
            self.groups=(self.members,)
            return
        require(gate.index==0 and self.members==(0,1) and census['tp']=={0:[0],1:[1]}
                and census['lb']=='internal' and census['development_only'] is True
                and census['profile']=='q4' and census['width']==1 and self.d.front['engines']==(0,1)
                and (settings() or self.prefix is True and census['async_scheduling'] is True)
                and all(x['runtime']['dp']==2 and (x['capacity']>0 if settings() else
                        x['capacity']==8) for x in self.identity),
                'UNSUPPORTED_CONTROL_TOPOLOGY')
        self.groups=tuple(tuple(census['tp'][e]) for e in range(2))
        if self.ep_snapshots or self.ep_temporary or self.replicated_queries or self.replicated_text:
            from fault_injection.b3.service_snapshot_ownership import Owners
            self.owners=Owners.bind(census,self.identity)
            require(self.owners.members==self.members,'EP_CONTROL_MEMBERS')
            self._describe_combination()

    def _describe_combination(self):
        reports=getattr(self.d,'combined_startup',None)
        if reports is not None:
            from .service_combined import assess, names, saturation
            self.combined_by_name = {n: assess(reports, self.owners, self.identity, n)
                                     for n in names()}
            self.combined_startup = self.combined_by_name[saturation()]
            for name, result in self.combined_by_name.items():
                if self.combined and result.get('binding'):
                    from fault_injection.b3.service_catalogue import CONTRACTS
                    result.update(execution_scope=('bound_shared_scale_edges' if CONTRACTS[name].mode=='previous_scale'
                                                   else 'bound_borrowed_inputs' if CONTRACTS[name].mode == 'previous'
                                                   else 'bound_visible_producers'),
                                  reason='COMBINED_REQUIRES_CURRENT_GRANT')
            if self.combined and getattr(self.d, 'persistent_startup', None) is not None:
                from .service_combined import assess_persistent
                from fault_injection.b3.service_persistent_spec import PERSISTENT_NAMES
                for n in PERSISTENT_NAMES:
                    rows = [r.get(n) if type(r) is dict else None for r in self.d.persistent_startup]
                    self.combined_by_name[n] = assess_persistent(rows, self.owners, self.identity, self.census, n)

    def join_ep(self,rows,key):
        """Missing read evidence never takes the cleanup path away."""
        from fault_injection.b3.service_expert_join import summarize
        reports=[r[key] for r in rows]
        try:
            require(len(rows)==len(self.held)==len(self.members)
                    and [r['rank'] for r in rows]==list(self.members) and
                    [r['boot'] for r in rows]==list(self.owners.boots)
                    and all(report['ticket']==held['unmodified']['ticket']
                            for report,held in zip(reports,self.held,strict=True)), 'EP_RECEIPT_SCOPE')
            if getattr(self,'ep_temporary',False):
                from fault_injection.b3.service_catalogue import CONTRACTS
                from fault_injection.b3.service_expert_join import packets
                from fault_injection.b3.environment import fingerprint
                epoch=fingerprint([self.current['key'],self.held[0]['operation'],self.layout.identity])
                opts = {}
                routing=routing_recipe(self,self.current['name'])
                if routing:
                    require(not getattr(self,'ep_layers',False) or
                            self.current['name'] in getattr(self,'route_names',()),'EP_ROUTE_CONFLICT')
                    if getattr(self,'route_axis',None):
                        from .service_ep_route import route_layers as packets
                        opts.update(paths=self.layer_paths)
                    else:
                        from .service_ep_route import route_packets as packets
                    opts.update(owners=self.owners,name=self.current['name'])
                elif len(self.members) != 2:
                    from fault_injection.b3.service_expert_join import GatherColumns
                    opts['columns']=GatherColumns(self.owners,self.identity)
                if getattr(self,'ep_layers',False) and not routing:
                    from fault_injection.b3.service_expert_layers import layer_packets as packets
                    opts['paths']=self.layer_paths
                    if getattr(self,'pair',None):
                        from .service_ep_stack_call import stack_packets as packets
                        opts.update(owners=self.owners,name=self.current['name'])
                joined=packets(reports,self.layout,self.members,k=self.topk,epoch=epoch,
                               mode=CONTRACTS[self.current['name']].mode,**opts)
            else:
                require(all(report['ticket']==held['undo']['scope']
                            for report,held in zip(reports,self.held,strict=True)), 'EP_UNDO_SCOPE')
                joined=summarize(reports,self.layout,self.members,k=self.topk)
        except (ValueError,RuntimeError,TypeError,KeyError,IndexError,OverflowError) as exc:
            for report in reports:
                report['first_failure']=report.get('first_failure') or type(exc).__name__+' '+str(exc)[:135]
                report.update(readers=0,attempts=dict(attempts=1,consumed=0,hits=0,skips=0,failed=1))
        else:
            for row,report in zip(rows,joined,strict=True):
                row[key]=report

    async def rpc(self,stage,**payload):
        rows=await self.d.rpc(stage,**payload)
        if stage=='status' and self.current and getattr(self,'resident',False):
            from .service_ep_resident import summarize
            require(tuple(r['rank'] for r in rows)==self.members and
                    all(r['binding']==self.current['key'] for r in rows),'EP_RESIDENT_STATUS')
            # Only the serialized public status request retains original
            # metadata. Internal drain/stop checks always stay compact.
            tap=getattr(self,'_resident_query',None)
            if tap is not None:
                original=[dict(r,report=dict(r['report'])) for r in rows]
            summarize(self.column_commit,rows)
            if tap is not None and all(r['report']['joined'] for r in rows):
                from .service_ep_resident import capture_resident
                try:
                    tap['resident_reads']=capture_resident(self.column_commit,original,
                                                          [r['report'] for r in rows])
                except ValueError as error:
                    if str(error) not in {'EP_LAYER_BUDGET','EP_LAYER_RAW','EP_PAGE_BUDGET','EP_PAGE_DATA'}:
                        raise
                    tap['resident_reads_unavailable']=str(error)
        if (stage=='status' and (getattr(self,'ep_snapshots',False) or getattr(self,'ep_temporary',False)) and self.current
                and not local_family(self.current.get('name')) and all(r['binding']==self.current['key'] for r in rows)):
            if getattr(self,'_ep_samples',None) is not None:
                rows=await self._sample_ep(rows)
            if _projection(self,self.current.get('name')):
                from .service_combined import reconcile
                self._combined_summary=reconcile(self,[r['report'] for r in rows])
            else:
                self.join_ep(rows,'report')
        return rows

    async def catalogue_sites(self,names,*,targeted=False):
        if not self.current:
            from fault_injection.b3.service_catalogue import ALIAS_NAME
            activate = targeted and names == [ALIAS_NAME] and settings() is not None
            return await self.resolve(names,catalogue=not activate)
        # The control lock is held. Use the exact binding so site_recipe
        # reads its pinned physical readers without a fresh permit or RPC.
        task=scope()
        require(self.current['name'] in task and self.pinned and
                self.pinned['site']==self.current['site'] and
                self.current['key']==[self.service,self.current['owner'],self.generation,self.current['name']]
                and self.boots=={str(x['rank']):x['boot'] for x in self.identity},
                'SERVICE_CATALOGUE_STALE')
        return {n:self.current if n==self.current['name'] else dict(
            reason='SERVICE_ALREADY_ACTIVE' if n in task else 'DEDICATED_TASK_ONLY') for n in names}

    async def resolve(self,names,*,catalogue=False):
        from fault_injection.b3.service_catalogue import CONTRACTS
        from fault_injection.b3.service_catalogue import PCP_NAME
        sites={name:dict(reason='PCP_NOT_ENABLED' if settings() and name==PCP_NAME and not pcp_declared()
                         else 'DEDICATED_TASK_ONLY') for name in names}
        for n, summary in getattr(self, 'combined_by_name', {}).items():
            if n in sites and summary.get('execution_scope') in ('joint_scales', 'joint_codes'):
                sites[n] = dict(reason=summary['reason'], recovery=summary['recovery'],
                                restart_authorized=False, executable=False)
        active=[n for n in names if n in scope()]
        if not active or self.current:
            return sites
        if self.single or settings():
            options={}
            if settings() and not catalogue:
                from fault_injection.b3.service_catalogue import ALIAS_NAME
                cfg=settings()
                if (active==[ALIAS_NAME] and 'attention.alias_write_loss' in cfg.permit
                        and (cfg.directory()/'cold').is_file() and not (cfg.directory()/'alias.json').exists()):
                    options['activate_alias']=True
            sites.update(await self.d.resolve(active,**options))
            if producers():
                verify_group=projection_adapter().verify_group
                for name in active:
                    item=sites[name]
                    if 'site' in item:
                        records=[item['discovery'][str(r)] for r in self.members]
                        verify_group(records,self.members)
                        if self.grouped:
                            item['readers']=records[0]['dispatch']['readers']
                        elif self.routed_inputs:
                            from .service_ep_inputs import reader_plan
                            item['readers']=reader_plan(records[0]['dispatch'])
            return sites
        rows=await self.rpc('resolve',names=active)
        ids={x['rank']:x for x in self.identity}
        for name in active:
            if native_ep() and CONTRACTS[name].mode=='weight':
                group={str(row['rank']):row['sites'][name] for row in rows}
                require(len(group)==len(rows) and set(group)==set(self.boots)
                        and all(v['executable'] is False and v['budget']['recovery']=='RESTART_REQUIRED'
                                and 'witness' not in v for v in group.values()),'EP_RESTART_BUDGET')
                sites[name]=dict(reason='RESTART_AUTHORIZATION_REQUIRED',executable=False,
                                 discovery=group,recovery='RESTART_REQUIRED')
                continue
            if catalogue:
                entries={row['rank']:row.get('sites',{}).get(name) for row in rows}
                if len(entries)!=len(rows) or set(entries)!=set(self.members) or any(
                        not entries.get(rank) for rank in self.members):
                    sites[name]=self._catalogue_refusal(entries,'SERVICE_MEMBER_UNPROVEN')
                    continue
                # Resident descriptions carry a scope requirement even on
                # success. Only the unanimous resident marker can proceed to
                # review_sites (full inventory, bindings) and the usual grant.
                restart_scope = getattr(self,'resident',False) and all(
                    item.get('reason')=='EXPLICIT_RESTART_SCOPE_REQUIRED' for item in entries.values())
                # A replicated reader advertises a candidate, never a grant.
                # Only a unanimous marker can reach binding and permit checks.
                candidate=(getattr(self,'replicated_text',False) or local_family(name)) and all(
                    item.get('candidate_only') is True and item.get('reason')=='DP2_READ_ONLY'
                    for item in entries.values())
                if not (restart_scope or candidate) and any(item.get('reason') for item in entries.values()):
                    sites[name]=self._catalogue_refusal(entries,'SERVICE_SITE_UNPROVEN')
                    continue
            records={r['rank']:r['sites'][name] for r in rows}
            if ((local_family(name) or getattr(self,'local_task',None))=='cache' and
                    not Path(os.environ['DCAT_SERVICE_TRIAL_FILE']).exists()):
                # A normal decode can materialize the native GDN launcher.
                # Report the read-only evidence without issuing a usable site.
                sites[name]=dict(reason='DP2_READ_ONLY',candidates={str(r):v for r,v in records.items()})
                continue
            try:
                if _projection(self,name):
                    from .service_combined import selection
                    sites[name]=selection(self,records,name)
                    continue
                if getattr(self,'resident',False):
                    from .service_ep_resident import review_sites
                    result=review_sites(self.census,self.identity,rows,name)
                    grants={permit(name,item['witness'],rank,self.members,self.boots)
                            for rank,item in records.items()}
                    require(len(grants)==1,'EP_RESIDENT_GRANT')
                    self._resident_sites=rows
                    sites[name]=dict(result,permit=grants.pop(),
                                     physical_readers=records[self.members[0]]['dispatch']['readers'],
                                     bound_paths=rows[0]['sites'][name]['dispatch']['paths'])
                    continue
                if getattr(self,'replicated_queries',False):
                    ordered = [records[r] for r in self.members]
                    adapter=projection_adapter()
                    subset=self.weight_layers if name in adapter.WEIGHTS else None
                    target=adapter.verify_sites(ordered,self.owners,self.identity,name,weight_layers=subset)
                    grants = {permit(name,x['witness'],r,self.members,self.boots) for r,x in records.items()}
                    require(len(grants)==1 and all(x['permit'] in grants for x in ordered),'DP_QUERY_PERMIT')
                    sites[name] = dict(site=ordered[0]['site'],permit=grants.pop(),
                                       discovery={str(r):v for r,v in records.items()},target=target)
                    if subset:
                        sites[name]['bound_paths']=adapter.weight_paths(ordered[0]['dispatch'],subset)
                    continue
                if (getattr(self,'ep_snapshots',False) or getattr(self,'ep_temporary',False)) and not local_family(name):
                    from fault_injection.b3.service_expert_replica import verify, verify_inputs
                    ordered=[records[r] for r in self.members]
                    layout=verify_inputs(ordered,self.owners,name,layered=ep_layers() or ep_routes()) if ep_packets() else verify(ordered,self.owners)
                    grants={permit(name,x['witness'],r,self.members,self.boots) for r,x in records.items()}
                    require(len(grants)==1 and all(x['permit'] in grants for x in ordered),'EP_TRIAL_DRIFT')
                    sites[name]=dict(site=ordered[0]['site'],permit=grants.pop(),
                                     discovery={str(r):v for r,v in records.items()},
                                     target=layout.identity,readers=ordered[0]['dispatch']['readers'])
                    continue
                require(all(x.get('candidate_only') is True for x in records.values()),'NO_CANDIDATE')
                if getattr(self,'replicated_text',False) or local_family(name) not in (None,'visual'):
                    verify_sites=local_adapter(name).verify_sites
                    target=verify_sites([records[r] for r in self.members],self.owners,self.identity,name)
                    grants={permit(name,x['witness'],r,self.members,self.boots) for r,x in records.items()}
                    require(len(grants)==1,'TEXT_TRIAL_DRIFT')
                    first=records[self.members[0]]
                    sites[name]=dict(site=first['site'],permit=grants.pop(),
                                     discovery={str(r):v for r,v in records.items()},target=target)
                    if ((local_family(name) or getattr(self,'local_task',None) in ('text','cache'))
                            and 'paths' in first['dispatch']):
                        sites[name]['bound_paths']=first['dispatch']['paths']
                    continue
                target=visual_target(self.census,ids,records,name,software=self.identity[0]['software']['sha256'])
                grants={permit(name,x['witness'],r,self.members,self.boots) for r,x in records.items()}
                require(len(grants)==1,'TRIAL_DRIFT')
                sites[name]=dict(site=target.site,permit=grants.pop(),
                                 discovery={str(r):v for r,v in records.items()},target=target.digest)
            except (KeyError,ValueError,RuntimeError) as exc:
                sites[name]=dict(reason=str(exc)[:180])
                if catalogue:
                    reason='SERVICE_SITE_UNPROVEN' if isinstance(exc,KeyError) else sites[name]['reason']
                    sites[name]=self._catalogue_refusal(records,reason)
        return sites

    def _catalogue_refusal(self,records,reason):
        # Keep local evidence, never a usable group site or a partial permit.
        candidates={}
        for rank in self.members:
            row=records.get(rank) or dict(reason='SERVICE_SITE_MISSING')
            candidate={k:row[k] for k in ('site','reason','witness','upstream') if k in row}
            for branch,key in source_notices(self,row):
                if branch is not None:
                    keys=candidate.setdefault(branch,dict(upstream=dict(unverified=[])))['upstream']['unverified']
                    if key not in keys:
                        keys.append(key)
            candidates[str(rank)]=candidate
        return dict(reason=reason,candidates=candidates)

    def cache_ready(self,row,*,empty=False):
        from fault_injection.b3.service_visual_cache import verify_worker
        # Admission already pins each boot and engine. Use the entire startup
        # roster for the ABI, not the model name or fields offered by one rank.
        roster=getattr(self,'identity',None)
        try:
            if not roster or tuple(w['rank'] for w in roster)!=tuple(self.members):
                return False
            runner=roster[0]['runtime']['runner']
            if any(w['runtime']['runner']!=runner for w in roster) or (runner=='v1' and not (self.v41 or linear_release())):
                return False
            verify_worker(row['encoder'],runner,empty=empty)
        except (KeyError, TypeError, ValueError):
            return False
        return True

    def terminal_columns(self, ctx, name, operation, rows, evidence):
        """Check a pinned stop under the existing hold. This method never returns a release."""
        from .service_ep_commit import ColumnCommit
        transaction=self.column_commit
        key=[ctx.service,ctx.owner,ctx.generation,name]
        require(type(transaction) is ColumnCommit and self.pair==('q4',2)
                and name==transaction.group.name and self.current['key']==key
                and transaction.groups==tuple(tuple(g) for g in self.groups)
                and self.boots=={str(r):boot for r,boot in transaction.members}
                and self.pinned['column_decision']==transaction.attachments
                and ctx.action=='disable' and evidence['operation']==operation,
                'EP_STOP_OWNER')
        marker=read_record(self.gate.root/'hold')
        require(marker==dict(service=ctx.service,operation=operation,key=key,
                             action='disable',stage='applied')
                and not any((self.gate.root/k).exists() for k in ('open','isolated'))
                and not self.gate.quarantined,'EP_STOP_HOLD')
        require(len(rows)==len(transaction.members),'EP_STOP_INCOMPLETE')
        for (rank,boot),r in zip(transaction.members,rows,strict=True):
            require(r['rank']==rank and r['boot']==boot and r['ok'] is r['synchronized'] is True
                    and r['binding'] is None and r['restart_required'] is r['recovery_required'] is True
                    and r['recovery_proven'] is False and r.get('partial_write',False) is False
                    and r.get('release_allowed') is False and self.cache_ready(r),
                    'EP_STOP_UNCERTAIN')
        proof=transaction.stopped(ctx,operation,[r['column_stop'] for r in rows])
        evidence['recovery_hold']=proof
        # Only this local exception carries a reconciled receipt. Never infer a
        # complete stop from a Worker-provided flag or arbitrary exception.
        pending=RestartPending('RESTART_REQUIRED')
        pending.stop=proof
        raise pending

    async def switch(self,ctx,name,evidence,start):
        # Native control is serialized on API 0. HTTP never holds this lease.
        from contextlib import nullcontext
        root=self.gate.root
        try:
            with (nullcontext(True) if settings() else lease(root,True)) as exclusive:
                require(exclusive and not (root/'isolated').exists() and
                        read_record(root/'open')['run']==self.service,'NOT_QUIESCENT')
                (root/'open').unlink()
                decision=await self._transition(ctx,name,evidence)
                require(not self.gate.quarantined and not (root/'isolated').exists(),'API_ISOLATED')
                if decision.get('code') == 'SERVICE_TRAFFIC_BUSY':
                    require(settings() and read_record(root/'hold')['stage']=='prepare'
                            and 'prepared_workers' not in evidence, 'BUSY_AFTER_MUTATION')
                    if ctx.action=='enable':
                        self.generation-=1
                else:
                    release_decision(ctx,name,decision,evidence,self.current,read_record(root/'hold'))
                (root/'hold').unlink()
                save(root/'open',dict(run=self.service,generation=self.generation))
                return decision
        except BaseException as exc:
            self.failure=dict(exit_code=5,code=type(exc).__name__+':'+str(exc)[:220],
                              recovery_required=True,traffic_released=False,
                              qualification_granted=False,evidence=evidence)
            if 'recovery_hold' in evidence:
                self.failure.update(recovery_proven=False,stop_proven=False,
                                    operation=evidence['operation'],service=ctx.service,
                                    generation=ctx.generation)
            if isinstance(exc,RestartPending):
                self.failure.update(code='RESTART_REQUIRED',restart_required=True,recovery_proven=False,
                                    outcome='restart_required',service=ctx.service,
                                    generation=ctx.generation,operation=evidence.get('operation'))
                proof=getattr(exc,'stop',None)
                if proof is not None and proof is evidence.get('recovery_hold'):
                    self.failure.update(proof)
            self.gate.abort(exc)
            if not isinstance(exc,Exception):
                raise
            return self.failure

    async def _transition(self,ctx,name,ev):
        g=self.gate
        key=[ctx.service,ctx.owner,ctx.generation,name]
        op=secrets.token_hex(16)
        enable=ctx.action=='enable'
        require(name in scope() and self.service==ctx.service and ctx.ranks==self.members,
                'CONTROL_SCOPE')
        ev.update(operation=op,profile=self.model_release['profile'] if linear_release() else 'exclusive-v41' if self.v41 else 'exclusive-q4',
                  calls=[],engines=list(self.d.front['engines']))
        current_front=single.frontend if self.single else frontend
        hold=dict(operation=op,service=ctx.service,action=ctx.action,key=key)
        site=ev['site']
        if enable:
            witnesses={r:x['witness'] for r,x in ev['discovery'].items()}
            pinned=dict(site=site,witnesses=witnesses,permit=ev['permit'])
            if getattr(self,'resident',False):
                pinned['physical_readers']=ev['discovery'][str(self.members[0])]['dispatch']['readers']
            if _projection(self,name):
                pinned['readers']=ev['readers']
            elif self.grouped and not local_family(name):
                pinned['readers']=ev['discovery'][str(self.members[0])]['dispatch']['readers']
        else:
            require(self.current['key']==key and self.pinned['site']==site,'STALE_CLEAN')
            pinned=self.pinned
        if enable and ev.get('restart_authorized') is True:
            require(settings() and ev['recovery']=='RESTART_REQUIRED','PERSISTENT_POLICY')
            pinned['restart_authorized']=True
        if pinned.get('restart_authorized'):
            hold['restart_authorized']=True
        data=dict(operation=op,stamp=ctx.stamp(),name=name,boots=self.boots,**pinned)
        if getattr(self,'routed_inputs',False):
            # Keep the descriptor with the controller's generation. Workers
            # receive exactly the pre-existing witness and permit fields.
            pinned['readers']=ev['readers']
            data.pop('readers',None)
        save(g.root/'hold',dict(hold,stage='prepare'))

        async def call(method,*args):
            require(not (g.root/'isolated').exists() and self.d.client is self.d.engine.engine_core
                    and self.d.front==current_front(self.d.engine,self.d.args),'COORDINATOR_CHANGED')
            entry=dict(method=method,start=time.monotonic())
            ev['calls'].append(entry)
            current=getattr(self.d,'scheduler_callable',None)
            utility=current() if current else self.d.client.call_utility_all_async
            out=await utility(method,*args)
            require(type(out) in (tuple,list) and len(out)==len(self.groups),'ALL_ENGINE_REPLIES_REQUIRED')
            entry['end']=time.monotonic()
            if method!='collective_rpc':
                entry['results']=list(out)
            return out

        async def state(expected, *, settle=False):
            # After final API delivery the DP loop can still be stepping dummy
            # batches until its next global vote. Never replay a mutating utility.
            async def sample():
                paused=await call('is_scheduler_paused')
                require(all(p is expected for p in paused),'PAUSE_DIVERGENCE')
                require(all(v is True for v in await call('is_running')),'ENGINE_STOPPING')
                if settings():
                    # New requests can be queued or already running after resume.
                    return False
                busy=await call('has_work')
                require(all(type(v) is bool for v in busy),'ENGINE_STATE_UNKNOWN')
                return any(busy)

            async def observe():
                for _ in range(64):
                    if not await sample():
                        return
                    require(settle and not expected,'ENGINE_BUSY')
                    await asyncio.sleep(.1)
                raise ValueError('DP2_ENGINE_BUSY')

            await asyncio.wait_for(observe(),30)


        domain=None
        blocks=[]
        resident=getattr(self,'resident',False)
        recovery={}
        if resident or snapshot_task():
            from fault_injection.b3.service_persistent_spec import command_recovery
            recovery['recovery']=command_recovery(name,resident=resident,snapshot=snapshot_task())
            if resident:
                recovery.update(counts_as_online_clean=False,execution_scope='all_routed_w4_only')
        async def work(stage,*,outcome=None,column=None):
            extra={}
            if snapshots and stage in ('drained','applied'):
                budget='allocation_budget' if stage=='drained' else 'remaining_budget'
                extra['votes']=ev[budget]['votes']
            # The control directory and receipts contain commitments only.
            if domain is not None and stage=='reserved':
                from fault_injection.b3.environment import fingerprint
                save(g.root/'hold',dict(hold,stage=stage,domain_digest=fingerprint(domain)))
                extra['domain']=domain
            elif resident:
                marker=dict(hold,stage=stage)
                if column is not None:
                    from fault_injection.b3.environment import fingerprint
                    marker['column_commitment']=fingerprint((self.members,column))
                save(g.root/'hold',marker)
                extra.update(column=column,ordered=list(self.members))
            else:
                save(g.root/'hold',dict(hold,stage=stage,**extra))
            from fault_injection.b3.service_catalogue import mutation_timeout
            rpc_timeout=mutation_timeout(name,50,native=native)
            responses=await call('collective_rpc','dcat_visual_step',rpc_timeout,
                                 (stage,dict(data,outcome=outcome,**extra)),None)
            rows=[]
            ev[stage]=rows
            # A missing member invalidates the group. Preserve only the observed
            # rank numbers for diagnosis, never opaque payloads or peak tensors.
            ev['unverified_replies'] = dict(stage=stage, ranks_by_engine=[
                [r.get('rank') for r in group if type(r) is dict and type(r.get('rank')) is int]
                if type(group) in (tuple,list) else None for group in responses])
            for i,rank,row in worker_rows(responses,self.groups,self.d.front['engines'],self.boots):
                if isinstance(row,dict):
                    block=row.pop('_local_maxima',None)
                    if enable and w13_trial() and stage=='drained':
                        blocks.append(block)
                    else:
                        require(block is None,'UNEXPECTED_PEAKS')
                rows.append(row)
                require(type(row) is dict and row['operation']==op and row['stage']==stage
                        and type(row['rank']) is int and row['rank']==rank
                        and type(row['engine']) is int and row['engine']==i
                        and row['boot']==self.boots[str(rank)] and row['name']==name
                        and row['site']==site
                        and all(row[k]==v and type(row[k]) is type(v) for k,v in ctx.stamp().items())
                        and type(row['ok']) is bool,'WORKER_IDENTITY')
            del ev['unverified_replies']
            # Validate the full ordered group before interpreting any refusal.
            # Never issue a rollback RPC on an unknown/partial write declaration.
            if not enable and stage=='applied' and getattr(self,'column_commit',None) is not None:
                self.terminal_columns(ctx,name,op,rows,ev)
            # Record terminal reload errors before demanding a device barrier.
            # Only a fully synchronized group can continue toward resume.
            check_recovery_group(rows,self.groups,self.boots,stage,ev)
            require(all(r.get('synchronized') is True for r in rows),'WORKER_IDENTITY')
            for row in rows:
                rank=row['rank']
                if not row['ok']:
                    require(enable and stage in ('budget','drained','reserved','applied') and row['refused'] is True
                            and row['binding'] in (None,key),'UNCERTAIN_REFUSAL')
                    ev.setdefault('first_refusal',row)
                elif enable and stage in ('budget','drained','reserved','applied','prepared','attached'):
                    require(row['permit']==data['permit'] and row['witness']==data['witnesses'][str(rank)],
                            'WORKER_GRANT_DRIFT')
            return rows

        ev['before']=await g.confirm(self.census,op)
        native=settings() is not None
        pause=getattr(self.d,'pause_method','pause_scheduler' if self.v41 else 'pause_generation')
        if native:
            if not await drain_native(g,call,pause,timeout=min(90, max(60, self.timeout - 30))):
                from .service_control import reject
                return reject('SERVICE_TRAFFIC_BUSY',resume_pending=g.draining is not None)
            await state(True)
        else:
            await state(False,settle=True)
        ev['prepared_workers']=await self.rpc('status')
        check_recovery_group(ev['prepared_workers'],self.groups,self.boots,'paused' if native else 'before_pause',ev)
        require(all(r['binding']==(None if enable else key) and r['synchronized'] is True
                    and self.cache_ready(r) for r in ev['prepared_workers']),'STALE_BINDING')
        if not native:
            require(all(v is None for v in await call(pause,'wait',False)),'WAIT_UNPROVEN')
            await state(True)
        ev['drained_apis']=await g.confirm(self.census,op)
        snapshots=enable and snapshot_task()
        scaled=getattr(self,'replicated_snapshots',False)
        require(scaled==(dp_scales() or dp_persistent()) and (not scaled or name in scope())
                and getattr(self,'weight_layers',None)==dp_layers(),'DP_SNAPSHOT_CONTROL')
        ep=getattr(self,'ep_snapshots',False)
        placement=None
        transient=getattr(self,'ep_temporary',False) and not local_family(name)
        paired_producers=_projection(self,name)
        if paired_producers:
            from fault_injection.b3.service_combined_scope import service_plan
            discovery = ev['discovery'] if enable else self.active_discovery
            expected=service_plan(name,self.owners,[discovery[str(r)] for r in self.members],
                                  profile=self.identity[0]['profile'])
            plan = expected if enable else self._active_plan
            require(plan == expected, 'COMBINED_PLAN_DRIFT')
            transient='expert' in plan.roles
        if transient and enable:
            from fault_injection.b3.service_expert_replica import verify_inputs
            sites=[ev['discovery'][str(rank)] for rank in self.members]
            if paired_producers:
                sites=[s['expert'] for s in sites]
            placement=verify_inputs(sites,self.owners,name,layered=ep_layers() or ep_routes())
            ev['placement']=placement.identity
        async def barrier(phase,label,*,prepared=None):
            start=time.monotonic_ns()
            rows=await work(phase)
            stop=time.monotonic_ns()
            require(all(self.cache_ready(r) and r['binding'] is None and (not r['ok'] or r['ready'] is True)
                        for r in rows),'SNAPSHOT_BARRIER_BUSY')
            if not all(r['ok'] for r in rows):
                return False
            try:
                ev[label]=verify_measurement(rows,self.members,sites,mode,phase,[start,stop],op,
                                             prepared=prepared)
                if prepared is not None:
                    verify_barriers(mode,sites,self.members,ev,placement=placement)
                return True
            except (ValueError,KeyError,TypeError) as exc:
                ev['first_refusal']=dict(error='SNAPSHOT_'+phase.upper()+' '+str(exc)[:120])
                return False

        admitted=True
        if snapshots:
            from fault_injection.b3.service_catalogue import CONTRACTS
            from fault_injection.b3.service_projection_snapshots import check_group, check_capacity
            from fault_injection.b3.service_snapshot_ballot import verify_barriers, verify_measurement
            sites=[ev['discovery'][str(rank)] for rank in self.members]
            mode=CONTRACTS[name].mode
            if ep:
                from fault_injection.b3.service_expert_replica import verify
                placement=verify(sites,self.owners)
                ev['placement']=placement.identity
            admitted=await barrier('budget','allocation_budget')
        if admitted:
            prepared=await work('drained')
            require(all(self.cache_ready(r) and r['binding']==(None if enable else key)
                    and (not r['ok'] or r['ready'] is True) for r in prepared),'READER_OR_BINDING')
            admitted=all(r['ok'] for r in prepared)
        if admitted and enable and getattr(self,'replicated_queries',False):
            try:
                projection_adapter().verify_copies(prepared,self.owners)
                if scaled:
                    ev['copied_before']=projection_adapter().snapshot_copies(sites,prepared,self.owners,'drained')
            except (ValueError, KeyError, TypeError) as exc:
                admitted=False
                ev['first_refusal']=dict(error='DP_QUERY_REPLICA_DRIFT '+str(exc)[:120])
        elif admitted and enable and getattr(self,'producers',False) and ep_inputs():
            if not projection_adapter().prepared_shards(prepared,ev['discovery'],self.members):
                admitted=False
                ev['first_refusal']=dict(error='EP_INPUT_SHARD_DRIFT')
        elif admitted and enable and paired_producers:
            from .service_combined import verify_prepared
            try:
                verify_prepared(prepared,ev['discovery'],self.owners,name,plan=plan,
                                profile=self.identity[0]['profile'])
            except (ValueError,RuntimeError,TypeError,KeyError) as exc:
                admitted=False
                ev['first_refusal']=dict(error='COMBINED_PREPARATION '+str(exc)[:120])
        elif admitted and enable and getattr(self,'grouped',False) and not local_family(name):
            from fault_injection.b3.service_expert_binding import prepared_shards
            routing=routing_recipe(self,name)
            opts={'route_owners':self.owners} if routing else {}
            if getattr(self,'ep_layers',False) and self.pair and not routing:
                opts.update(route_owners=self.owners,column_name=name)
            if not prepared_shards(prepared,ev['discovery'],self.members,**opts):
                admitted=False
                ev['first_refusal']=dict(error='EXPERT_SHARD_DRIFT')
        elif admitted and enable and getattr(self,'producers',False) and not local_family(name):
            replica=projection_adapter().ProducerBinding.replica_field
            index=[r['unmodified'][replica] for r in prepared]
            if not index[0] or len(set(index))!=1:
                admitted=False
                ev['first_refusal']=dict(error='SHARED_DOWN_SCALE_DRIFT' if replica=='down_scale_sha256'
                                         else 'V41_INDEX_REPLICA_DRIFT' if v41_queries() else 'QSA_REPLICA_DRIFT')
        if admitted and snapshots:
            try:
                check_group(CONTRACTS[name].mode,sites,prepared,placement=placement)
                if w13_trial():
                    from fault_injection.b3.service_expert_w13 import collect
                    domain=collect(prepared,self.members,op,blocks)
                ev['snapshot_capacity']=check_capacity(CONTRACTS[name].mode,sites,prepared,self.members)
            except (ValueError,KeyError,TypeError) as exc:
                admitted=False
                ev['first_refusal']=dict(error='SNAPSHOT_PREPARE '+str(exc)[:120])
        if admitted and snapshots:
            admitted=await barrier('reserved','remaining_budget',prepared=prepared)
        if not admitted:
            require(not resident,'EP_RESIDENT_DECLINED')
            outcome='no_write'
            require(all(r['no_write_proven'] is True and (not snapshots or r['snapshot_bytes_held']==0)
                        for r in await work(outcome)),'NO_WRITE')
        else:
            if resident and enable:
                from .service_ep_resident import commit_columns
                applied=await commit_columns(self,ctx,name,op,prepared,work,ev)
                pinned['column_decision']=self.column_commit.attachments
            else:
                applied=await work('applied')
            committed=all(r['ok'] for r in applied)
            require(not resident or enable and committed,'EP_RESIDENT_NO_RELEASE')
            if committed and snapshots:
                try:
                    check_group(CONTRACTS[name].mode,sites,prepared,applied,placement=placement)
                    if scaled:
                        ev['copied_after']=projection_adapter().snapshot_copies(sites,applied,self.owners,'applied')
                        require(ev['copied_before'].get('protected')==ev['copied_after'].get('protected'),
                                'QSA_PROTECTED_MISMATCH')
                    if w13_trial():
                        if not all(a['written']['target_sha256']==r['target_sha256']
                                   for a,r in zip(applied,ev['reserved'],strict=True)):
                            raise ValueError('GROUP_W13_COMMIT')
                except (ValueError,KeyError,TypeError) as exc:
                    committed=False
                    ev['first_refusal']=dict(error='SNAPSHOT_APPLY '+str(exc)[:120])
            if committed and enable and paired_producers:
                try:
                    plan.check(applied, 'COMBINED_INSTALL_BRANCHES')
                except ValueError as exc:
                    committed=False
                    ev['first_refusal']=dict(error=str(exc))
            if not committed:
                outcome='rolled_back'
                reversed_rows=await work(outcome)
                if paired_producers:
                    plan.check(reversed_rows, 'COMBINED_ROLLBACK_BRANCHES')
                for r in reversed_rows:
                    require_idle(r)
            else:
                outcome='applied'
                if scaled and not enable:
                    self.owners.clean(self.held,applied)
                if paired_producers and not enable:
                    from .service_combined import finish
                    ev['combined']=finish(self,applied)
                elif (ep or transient) and not enable:
                    if ep:
                        self.owners.clean(self.held,applied)
                    else:
                        require(all(a['operands']==b['unmodified'] for a,b in
                                    zip(applied,self.held,strict=True)),'EP_INPUT_CLEAN')
                    self.join_ep(applied,'final')
                for r in applied:
                    if enable:
                        require(r['binding']==key and r['binding_verified'] is r['armed'] is True,
                                'INSTALL_UNPROVEN')
                    else:
                        require_idle(r)
            # Even a failed prefix reset may have modified some pools. Never
            # retry a reset or infer that old caches survived the failure.
            try:
                await reset_caches(call,ev,prefix=self.prefix,single=self.single)
            except Exception as exc:
                from fault_injection.b3.service_catalogue import NATIVE_CONTRACTS
                if not enable and settings() and NATIVE_CONTRACTS[name].persistent:
                    raise RestartPending('RESTART_REQUIRED') from exc
                raise
        verified=await work('verify',outcome=outcome)
        armed=enable and outcome=='applied'
        if paired_producers and not armed and outcome!='no_write':
            plan.check(verified, 'COMBINED_AUDIT_BRANCHES')
        for r in verified:
            require(r['binding']==(key if armed else None) and self.cache_ready(r),
                    'OWNER_OR_READER')
            if outcome!='no_write':
                require(self.cache_ready(r,empty=True),'STALE_ENCODER')
            if armed:
                require(r['binding_verified'] is True,'NOT_BOUND')
            elif outcome!='no_write':
                require_idle(r)
        # work('verify') checked every terminal receipt before native resume.
        ev['release_apis']=await g.confirm(self.census,op)
        await state(True)
        require(not g.quarantined and read_record(g.root/'hold')==dict(hold,stage='verify'),
                'RELEASE_OWNER')
        async def resume():
            require(all(v is None for v in await call('resume_scheduler')),'RESUME_UNPROVEN')
            await state(False)
            ev['after']=await g.confirm(self.census,op)

        if not native:
            await resume()
            for i in self.census['apis']:
                require(ev['before'][i]['accepted']==ev['after'][i]['accepted'],'TRAFFIC_CHANGED')
        confirmed=await self.rpc('status')
        check_recovery_group(confirmed,self.groups,self.boots,'before_resume' if native else 'after_resume',ev)
        for r in confirmed:
            require(r['binding']==(key if armed else None) and r['synchronized'] is True
                    and self.cache_ready(r,empty=outcome!='no_write'),'POST_STATUS')
        if native:
            await resume()
        after=ev['after']
        if scaled:
            self.held=prepared if armed else None
        if ep or transient or paired_producers:
            self.held=prepared if armed else None
        if ep or transient:
            self.layout=placement if armed else None
            self.topk=sites[0]['dispatch']['k'] if armed else None
            if getattr(self,'ep_layers',False) or getattr(self,'route_axis',None):
                self.layer_paths=tuple(sites[0]['dispatch']['paths']) if armed else None
        if paired_producers and armed:
            from .service_combined import joined_status
            ev['combined']=joined_status([r['report'] for r in confirmed],
                [ev['discovery'][str(r)] for r in self.members],self.owners,self.identity,
                key=key,operation=op,plan=plan)
        self._active_plan = plan if paired_producers and armed else None
        self.pinned=pinned if armed else None
        # For list/show only. Neither the clean token nor Worker RPC payload
        # may acquire extra fields from the activation's discovery.
        self.active_discovery=ev['discovery'] if armed else None
        self.current=dict(name=name,owner=ctx.owner,key=key,site=site) if armed else None
        self.completed=0
        self.completed_at_enable=after[0].get('complete') if armed and self.census['api_count']==1 else None
        return dict(exit_code=0 if outcome=='applied' else 4,outcome=outcome,ranks=verified,
                    active_key=self.current,recovery_proven=not armed,qualification_granted=False,
                    **recovery)


def worker_rows(responses,groups,engines,boots):
    require(len(responses)==len(groups)==len(engines),'ENGINE_COUNT')
    if len(groups)>1 or (settings() and not single_engine()):
        require(all(type(e) is int for e in engines) and set(engines)==set(range(len(groups))),'ENGINE_SET')
        yield from ordered_workers(dict(zip(engines,responses,strict=True)),groups,boots)
        return
    require(len(groups)==1 and engines==(0,),'SINGLE_ENGINE')
    for i,(group,ranks) in enumerate(zip(responses,groups)):
        require(isinstance(group,(tuple,list)) and len(group)==len(ranks),'WORKER_COUNT')
        for rank,row in zip(ranks,group):
            yield i,rank,row


def record_persistent_startup(view, discovery):
    """Preserve the identity RPC's read-only evidence outside selectable sites."""
    reports = getattr(discovery, 'persistent_startup', None)
    if reports is None:
        return
    from fault_injection.b3.service_combined_scope import installed
    manifest, _ = installed()
    view['persistent_startup'] = dict(
        schema='persistent-startup.1', run=discovery.front['run'], api_boot=discovery.api_boot,
        implementation=discovery.identity[0]['software']['sha256'], manifest=manifest,
        executable=False, restart_authorized=False, workers=reports)


async def start(app,*,entry=None):
    from .service_discovery import snapshot
    directory=environment()
    if settings():
        pin_layout(app.state.engine_client.vllm_config.parallel_config)
    sources=validate(app.state.args)
    ingress=bind_ingress(app,entry,paired_layout())
    require(not hasattr(app.state,'dcat_control') and not any(
            getattr(r,'path','')=='/b3/control' for r in app.routes),'OTHER_CONTROL')
    discover=single.SingleDiscovery if single_engine() else ReplicaDiscovery
    discovery=discover(app.state.engine_client,app.state.args)
    from vllm.v1.engine import core
    from fault_injection.b3.bindings.interfaces import scheduler_edges
    independent = discovery.front.get('independent', False)
    endpoint = (core.EngineCoreProc if single_engine() or len(discovery.front['engines']) == 1
                or independent else core.DPEngineCoreProc)
    legacy = not callable(getattr(endpoint,'pause_generation',None))
    protocol=scheduler_interface(endpoint,discovery.client,legacy=legacy)
    discovery.pause_method = 'pause_scheduler' if legacy else 'pause_generation'
    discovery.scheduler_callable=scheduler_edges(endpoint,discovery.client,legacy)
    await discovery.start()
    gate=PairGate(directory,discovery)
    gate.check_ingress=ingress
    try:
        view=await snapshot(discovery,sorted(scope()),phase='startup')
        if selected_service() is not None:
            view['model_release']=selected_service().receipt
        record_persistent_startup(view, discovery)
        view['scheduler_sources']=sources
        view['scheduler_protocol']=protocol
        reference=single.STACK if v41() else STACK
        view['scheduler_unverified']=[k for k,v in reference.items() if sources.get(k)!=v]
        view['dedicated']=True
        if ingress is not None:
            ingress()
            view['dedicated_ingress']=dict(cli=list(app.state.args.middleware),
                outer_to_inner=list(reversed(app.state.args.middleware)),runtime_checked=True)
        count=discovery.front['api_count']
        require(type(count) is int and (1<=count and gate.index==0 if settings() else
                count in ((1,) if paired_layout() else (1,2))) and type(gate.index) is int
                and 0<=gate.index<count,'API_LAYOUT')
        path=directory/('start-'+str(gate.index))
        # The run directory is private and never reused. Duplicate processes
        # must not overwrite the original registration during startup.
        (directory/('registration-'+str(gate.index))).touch(exist_ok=False)
        require(not path.exists(),'API_RESTART')
        save(path,view)
        if not settings():
            gate.reader=asyncio.create_task(gate.respond())
        if gate.index==0:
            indexes=range(1 if settings() else count)
            paths=[directory/('start-'+str(i)) for i in indexes]
            async def peers():
                while not all(p.is_file() for p in paths):
                    require(not (directory/'isolated').exists(),'PEER_FAILED')
                    await asyncio.sleep(.1)
            await asyncio.wait_for(peers(),90)
            check_registrations(directory,indexes)
            records=[read_record(p) for p in paths]
            require(all(r['dedicated'] is True and r['frontend']['api_index']==i and
                        r.get('scheduler_protocol')==protocol
                        for i,r in enumerate(records)), 'PEER_CONTROL')
            if single_engine():
                census=discovery.census(records[0])
            else:
                census=merge_views(records)
            control=PairedControl(gate,census)
            if settings():
                from fault_injection.b3.bindings.config import publish
                publish(settings(), discovery, view['sites'], scope())
            await gate.confirm(census,'startup')
            reference=getattr(control,'recheck_reference',None)
            if reference is not None:
                from .service_resident_recheck import compare_start
                await asyncio.wait_for(compare_start(control,records[0],reference),control.timeout)
            gate.listener=LocalControl(control)
            await gate.listener.start()
            save(directory/'open',dict(run=gate.epoch,generation=0))
        return gate
    except BaseException as exc:
        gate.abort(exc)
        await gate.close()
        raise


STACK = {
    "v1/engine/core.py": "7d1fd5b0f520a087e26459a06f9161e5ad710f71e9e39b5c1d8380d72c32a973",
    "v1/engine/core_client.py": "f3c6aa4e0a0d7ab4850de053cab3adc4541a13fd6538672bf10582961de5fcbc",
    "v1/core/sched/scheduler.py": "0f75e0e91ea22af8a79e80af4d187630c043509bdcd7b18098f4ec10e6b10c47",
    "v1/core/block_pool.py": "6ce9df56a0b90c9859a32820b2097528ff1c1aca1c371b0142886933c1413872",
    "v1/core/kv_cache_coordinator.py": "bd5781f9b400568f36f055a01bd3ce7c91deb014a3c194c9a49a23c1faa9aeb9",
    "v1/core/encoder_cache_manager.py": "b4fec408059ab6d8ca19ccc8f93fe33ce599ec76e1cde50b836af4518cf2b634",
    "config/parallel.py": "0a382b1809f556a845238a52ee124d78717d9f274c6ece641ca4122c5bd7e98c",
    "v1/engine/async_llm.py": "daf66e476d8879f09625807f24e7250a042feb42042e2fe04ce39023e57de4a6"
}

def _projection(controller, name):
    return (getattr(controller,'combined',False) and not routing_recipe(controller,name)
            and not local_family(name))
