"""One installed control path for dcat and the validation driver."""
import asyncio
from fault_injection.b3.bindings.config import settings
import secrets
import time

from fault_injection.b3.service_catalogue import describe, VOCAB_NAME, ORDER_NAME, NONFINITE_NAME, FP16_RANGE, SAMPLING_NAME, RANGE_NAME, DESTINATION_NAME, MASS_NAME, QUERY_TILING, PATCH_NAMES, TP_NAME
from fault_injection.b3.target_filter import select
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_worker import RECIPES, software
from .b3_control import Ingress, checked
from .service_engine import boundary, fence
from .service_transition_evidence import Transition


def check(ok, code):
    if not ok:
        raise RuntimeError(code)


def recipe(name, identity=None, site=None):
    runtime = (identity or {}).get('runtime') or {}
    from fault_injection.b3.bindings.adapters import LAYOUTS
    model = next((a.key for a in LAYOUTS if a.projection.role == runtime.get('model_role')), None)
    if name == SAMPLING_NAME and identity and 'sampling_adapter' in identity:
        model = identity['sampling_adapter']
    return describe(name, model, site)


def routing_recipe(controller,name):
    return getattr(controller,'ep_routing',False) or name in getattr(controller,'route_names',())


def grouped_recipe(controller,name):
    projection_names=getattr(controller,'projection_names',None)
    if routing_recipe(controller,name):
        return True
    if projection_names is not None and name not in projection_names:
        return False
    # This only controls the reader descriptor. It must not select the Q4
    # binding implementation or alter a worker's trial authorization.
    return getattr(controller,'grouped',False) or getattr(controller,'routed_inputs',False)


def bound_recipes(controller):
    # Dedicated packed codes are never selectable on a general controller.
    if settings():
        from .service_dedicated_worker import scope
        return scope()
    return controller.resident_names if getattr(controller,'resident',False) else RECIPES


def unbound_reason(name):
    '''Only native catalogue entries have a model or topology explanation.'''
    from fault_injection.b3.service_catalogue import CONTRACTS
    if not settings() or not isinstance(name, str) or name not in CONTRACTS:
        return None
    from fault_injection.b3.bindings.declarations import applicability
    from fault_injection.b3.bindings.topology import pcp_size
    from fault_injection.b3.service_model_manifest import service
    _, reason = applicability(service().release.native_document, name, pcp_size=pcp_size())
    return reason or 'DEDICATED_TASK_ONLY'


def source_notices(controller, row):
    """Read only declared role diagnostics. Never retain branch tickets in a refusal."""
    plan = getattr(controller, '_active_plan', None)
    if plan is not None:
        roles = plan.roles
    else:
        from fault_injection.b3.service_projection_plan import FIELDS, reviewed_groups
        roles = tuple(dict.fromkeys(group['adapter'] for model in FIELDS
                                    for group in reviewed_groups(model)))
    for branch in (None, *roles):
        target = row if branch is None else row.get(branch)
        info = target.get('upstream') if isinstance(target, dict) else None
        keys = info.get('unverified') if isinstance(info, dict) else None
        if isinstance(keys, (list, tuple)):
            for key in keys:
                if isinstance(key, str) and key:
                    yield branch, key


def catalogue_environment(controller, name, selected):
    """Report a binding or a candidate. Never construct a trial grant here."""
    env = controller.environment(name, selected)
    active = selected is controller.current
    reason = selected.get('reason') or ''
    records = (getattr(controller,'active_discovery',None) if active else
               selected.get('discovery') or selected.get('candidates')) or {}
    notices = {}
    for rank in controller.members:
        row = records.get(str(rank), {})
        for branch, key in source_notices(controller, row):
            notices.setdefault(key, {})[rank, branch] = dict(rank=rank, branch=branch)
    if notices:
        env['warnings'] = [dict(code='SOURCE_IDENTITY_UNVALIDATED', key=key,
                                locations=list(notices[key].values())) for key in sorted(notices)]
    refusals = {r: row['reason'] for r, row in records.items()
                if not selected.get('site') and row.get('reason')}
    codes = {s.split()[-1] for s in (*refusals.values(), reason) if s.strip()}
    read_only = 'SERVICE_READ_ONLY' in codes or reason == 'DP2_READ_ONLY'
    candidates = [rank for rank in controller.members
                  if records.get(str(rank), {}).get('site') and records[str(rank)].get('witness')]
    if active:
        capability, authorization = 'bound', 'checked_at_enable'
    elif selected.get('inapplicable'):
        capability, authorization = 'out_of_scope', 'not_checked'
        env['state'] = 'unavailable'
    elif selected.get('site'):
        capability, authorization = 'available', 'checked' if selected.get('permit') else 'not_checked'
    else:
        capability = ('out_of_scope' if reason == 'DEDICATED_TASK_ONLY' else
                      'candidate' if candidates and len(candidates) == len(controller.members) else
                      'unknown')
        authorization = ('denied' if any(s.startswith('SERVICE_TRIAL_') for s in codes)
                         else 'missing' if read_only else 'not_checked')
        # Lack of evidence or permission cannot establish incompatibility.
        env['state'] = 'unknown'
    return dict(env, capability=capability, authorization=authorization, verification='unvalidated',
                runtime='active' if active else 'busy' if controller.current else 'idle',
                rank_reasons=refusals, candidate_ranks=candidates)


def site_recipe(controller, name, identity, selected):
    """Report the resolved reader plan. A generic name alone is not a dispatch."""
    if selected.get('inapplicable'):
        # A missing role has no concrete reader to resolve on this model.
        return dict(describe(name), consumer=None)
    site=selected.get('site')
    if getattr(controller,'resident',False):
        from .service_ep_resident import METHOD, W4_CODE, packed_recipe
        from fault_injection.b3.service_persistent_spec import command_recovery
        check(controller.resident_names==(name,),'EP_RESIDENT_RECIPE')
        result=packed_recipe(site) if name==W4_CODE else recipe(name,identity,site)
        result.update(restore='停用后保持整服隔离，需单独授权重启并核验新实例。不能在线恢复。',
                      recovery=command_recovery(name,resident=True,snapshot=False),requires_restart_authorization=True,
                      execution_scope='all_routed_w4_only', counts_as_online_clean=False,
                      consumer=None)
        if site:
            descriptor=controller.pinned if selected is controller.current else selected
            check(descriptor and descriptor['site']==site,'EP_RESIDENT_SITE')
            readers=descriptor['physical_readers']
            result.update(consumer=','.join(sorted(set(readers['w13']) | {readers['w2']})),
                          reader_bindings=readers,physical_binding=METHOD)
        return result
    result=recipe(name,identity,site)
    if settings() and result.get('mode') in ('expert_code_lsb','weight','weight_scale','vocabulary_int8'):
        result.update(recovery='NATIVE_RELOAD', requires_restart_authorization=False,
                      snapshot_bytes=0, on_reload_failure='RESTART_REQUIRED')
    joint=getattr(controller,'combined_by_name',{}).get(name,{})
    if joint and result.get('mode') in ('weight','weight_scale'):
        from fault_injection.b3.service_persistent_spec import persistent_spec
        spec=persistent_spec(name)
        variant=spec.describe()
        check(not site and joint['name']==name and joint['execution_scope']==spec.execution_scope
              and joint['variant']==variant and joint['recovery']==variant['recovery']
              and joint['executable'] is False and joint['restart_authorized'] is False,
              'COMBINED_SCALE_RECIPE')
        result.update(recovery=variant['recovery'], requires_restart_authorization=True,
                      physical_operands={k:variant[k] for k in ('linear','routed')},
                      execution_scope=joint['execution_scope'], counts_as_online_clean=False,
                      restore='停写后保持整服隔离。须另获授权重启并核实新实例、原始权重、缓存及正常推理。',
                      metric=('W8 与 W4 尺度读回、权重码保持' if joint['execution_scope']=='joint_scales'
                              else 'W8 与 W4 码值读回、尺度保持') + '、实际消费与停写回执', consumer=None)
        if spec.mode=='weight':
            result.update(relation='、'.join(f'{b.encoding} 码值加 {b.gain} 并饱和到 INT{b.bits}'
                                           for b in (spec.linear,spec.routed)), gain_scope='linear')
        return result
    if name in getattr(controller,'snapshot_names',()):
        from fault_injection.b3.service_persistent_spec import command_recovery
        result.update(recovery=command_recovery(name,resident=False,snapshot=True),
                      restore='排空后按已绑定的局部范围原址恢复快照，核对派生对象、读回及缓存。')
    if not grouped_recipe(controller,name) or not site:
        return result
    from fault_injection.b3.service_catalogue import CONTRACTS, PROJECTION
    readers=selected.get('readers')
    if readers is None:
        pinned=controller.pinned
        check(pinned and pinned['site']==site and controller.current is selected, 'SERVICE_READER_SCOPE')
        readers=pinned['readers']
    if getattr(controller,'combined',False) and not routing_recipe(controller,name):
        from .service_combined import site as bound_site
        if CONTRACTS[name].mode=='previous_scale':
            edge=readers.get('scale_edge',{})
            check(site==bound_site(name) and readers['qsa'] and 'expert' not in readers
                  and edge.get('target')=='qkv' and edge.get('control')=='index'
                  and all(p['share_eligible'] and p['qkv']!=p['index'] for p in readers['qsa']),
                  'COMBINED_READER_SCOPE')
            result.update(consumer_role=PROJECTION.consumer,reader_bindings=readers,
                          execution_scope='bound_shared_scale_edges',uncovered=readers['missing'])
            return result
        gap=any(v.get('role')=='qsa' and v.get('reason')=='FUSED_PAIR_READER_UNBOUND'
                and v.get('layers') for v in readers['missing'])
        check(site==bound_site(name) and (readers['qsa'] or gap) and readers['expert'],
              'COMBINED_READER_SCOPE')
        consumers={*readers['expert']['w13'],readers['expert']['w2']}
        if readers['qsa']:
            consumers.add(result['consumer'])
        result.update(consumer_role=PROJECTION.consumer,reader_bindings=readers,
                      consumer=','.join(sorted(consumers)),
                      execution_scope=('bound_borrowed_inputs' if CONTRACTS[name].mode == 'previous'
                                       else 'bound_visible_producers'),uncovered=readers['missing'])
        return result
    if routing_recipe(controller,name):
        from fault_injection.b3.service_expert_binding import ROUTE_NAMES, routing_reader
        from fault_injection.b3.service_reader_bindings import grouped_readers
        spec=CONTRACTS[name]
        check(name in ROUTE_NAMES and result.get('role')==spec.role.key
              and identity['runtime'].get('model_role')=='qkv','SERVICE_READER_ROLE')
        route=routing_reader(spec)
        count=1
        if getattr(controller,'route_axis',None):
            if selected is controller.current:
                count=len(controller.layer_paths)
            else:
                group=selected.get('discovery',{})
                paths=group[str(controller.members[0])]['dispatch']['paths']
                check(all(row['dispatch'].get('layer_axis')==controller.route_axis and
                          row['dispatch']['paths']==paths for row in group.values()),'SERVICE_ROUTE_AXIS')
                count=len(paths)
            check(count>1,'SERVICE_ROUTE_AXIS')
        check(result['consumer']==route['consumer'] and readers==grouped_readers([True]*count),
              'SERVICE_ROUTE_READERS')
        if selected is controller.current:
            check(selected['name']==name and controller.pinned['site']==site
                  and controller.pinned['readers']==readers,'SERVICE_READER_SCOPE')
        else:
            group=selected.get('discovery',{})
            check(set(group)==set(map(str,controller.members)) and all(
                row['site']==site and row['role']==spec.role.key and
                row['dispatch'].get('routing_reader')==route and
                row['dispatch'].get('readers')==readers for row in group.values()),
                'SERVICE_ROUTE_BINDING')
        # W13 and W2 witness expert execution. The mutated argument is read
        # at the selector or token merge, not at the grouped matrix product.
        result.update(consumer_role=spec.role.consumer,reader_bindings=readers,
                      routing_reader=route)
        return result
    check(result.get('role')==PROJECTION.key and CONTRACTS[name].role==PROJECTION,
          'SERVICE_READER_ROLE')
    result.update(consumer_role=PROJECTION.consumer,
                  consumer=','.join(sorted(set(readers['w13']) | {readers['w2']})),
                  reader_bindings=readers)
    return result


def reject(code, **extra):
    return dict(exit_code=4, code=code, state_unchanged=True, **extra)


class Controller:
    def __init__(self, engine, *, timeout=150):
        self.engine, self.timeout = engine, timeout
        self.members = ()
        pc = engine.vllm_config.parallel_config
        check(getattr(pc, 'data_parallel_size', 1) == 1, 'SERVICE_MULTIPLE_ENGINES_UNPROVEN')
        self.world = pc.tensor_parallel_size * getattr(pc,'prefill_context_parallel_size',1)
        check(type(self.world) is int and self.world > 0, 'SERVICE_TP_UNREVIEWED')
        self.gate = Ingress()
        self.lock = asyncio.Lock()
        self.service = secrets.token_hex(16)
        self.generation = self.completed = 0
        self.current = None
        self.failure = None

    async def rpc(self, stage, **data):
        if stage != 'identity':
            data['boots'] = self.boots
        replies = await self.engine.collective_rpc('dcat_service', args=(stage, data), timeout=self.timeout)
        if stage == 'identity':
            check(isinstance(replies, list) and len(replies) == self.world and
                  all(r.get('ok') is True for r in replies), 'SERVICE_SETUP:' + repr(replies)[:420])
            first = replies[0]['identity']
            members = tuple(first.get('pcp_group',first['tp']))
            check(len(set(members)) == self.world == len(members) and
                  all(type(r) is int and r >= 0 for r in members), 'SERVICE_TP_GROUP')
            self.members = members
        checked(replies, self.members)
        by_rank = {r['rank']: r for r in replies}
        rows = [by_rank[rank] for rank in self.members]
        if stage != 'identity':
            check({str(r['rank']): r['boot'] for r in rows} == self.boots, 'SERVICE_BOOT_DRIFT')
        return rows

    async def start(self):
        receipts = await self.rpc('identity')
        self.identity = [r['identity'] for r in receipts]
        self.boots = {str(r['rank']): r['boot'] for r in receipts}
        check(len(set(self.boots.values())) == self.world, 'SERVICE_DUPLICATE_WORKER')
        installed = software()
        for rank, x in zip(self.members, self.identity):
            check(x['rank'] == rank and x['boot'] == self.boots[str(rank)] and x.get('pcp_group',x['tp']) == list(self.members)
                  and x['eager'] is True and x['software']['sha256'] == installed['sha256'],
                  'SERVICE_INSTALLATION')
            if x.get('ep') is not None:
                check(len(x['ep']) == self.world and set(x['ep']) == set(self.members), 'SERVICE_EP_GROUP')
            for k in ('capacity', 'prefix', 'async_scheduling', 'profile', 'ep'):
                check(x[k] == self.identity[0][k], 'SERVICE_PROFILE_DRIFT:' + k)
            for k in ('hardware', 'runtime', 'versions', 'plugin', 'measure'):
                check(x.get(k) == self.identity[0].get(k), 'SERVICE_RUNTIME_DRIFT:' + k)
        self.prefix = self.identity[0]['prefix']
        check(type(self.prefix) is bool, 'SERVICE_PREFIX_UNKNOWN')

    async def resolve(self, names, *, activate_alias=False):
        request = {'activate_alias':True} if activate_alias else {}
        rows = await self.rpc('resolve', names=names, **request)
        check(checked(rows, self.members), 'SERVICE_RESOLUTION_FAILED')
        if settings():
            from fault_injection.b3.service_catalogue import ALIAS_NAME
            from fault_injection.b3.bindings.config import complete_deferred
            if ALIAS_NAME in names and complete_deferred(settings(), self.boots, rows):
                rows = await self.rpc('resolve', names=names)
                check(checked(rows, self.members), 'SERVICE_RESOLUTION_FAILED')
        result = {}
        for name in names:
            sites = [row['sites'][name] for row in rows]
            denied = [(row['rank'], s['reason']) for row, s in zip(rows, sites) if s.get('reason')]
            group = {str(row['rank']): s for row,s in zip(rows,sites)}
            teams = [self.members]
            if settings() and hasattr(self, 'groups') and not sites[0].get('layout') == 'declared':
                teams = [self.groups[i] for i in range(len(self.groups))]
                check(tuple(r for tp in teams for r in tp) == tuple(self.members), 'TP_ORDER')
            if denied:
                result[name] = dict(reason=repr(denied), discovery=group)
            elif (not sites[0].get('site') or not sites[0].get('permit') or
                  any(not s.get('witness') or any(s.get(k) != sites[0].get(k)
                      for k in ('site','method','permit','role')) for s in sites)
                  or any(group[str(r)].get(k) != group[str(tp[0])].get(k)
                         for tp in teams for r in tp for k in ('replica','dispatch'))):
                result[name] = dict(reason='SERVICE_SITE_DRIFT', discovery=group)
            else:
                if sites[0].get('layout')=='declared':
                    from fault_injection.b3.bindings.linear import verify_group
                    verify_group(name,sites,self.identity)
                    result[name]=dict(site=sites[0]['site'],permit=sites[0]['permit'],discovery=group,
                                      bound_paths=sites[0]['paths'])
                    continue
                if name in PATCH_NAMES:
                    from fault_injection.b3.service_visual_site import validate_group
                    try:
                        for tp in teams:
                            validate_group([group[str(r)] for r in tp],tp,RECIPES[name])
                        check(callable(getattr(self.engine,'reset_encoder_cache',None)),'PATCH_CACHE_UNSUPPORTED')
                    except (KeyError,TypeError,IndexError,AttributeError,ValueError,RuntimeError) as exc:
                        result[name] = dict(reason='IMAGE_ADMISSION:'+str(exc)[:144], discovery=group)
                        continue
                if name in (VOCAB_NAME,ORDER_NAME,NONFINITE_NAME,FP16_RANGE,SAMPLING_NAME,RANGE_NAME,DESTINATION_NAME,MASS_NAME,QUERY_TILING,TP_NAME):
                    if name==ORDER_NAME and sites[0].get('branch')=='router_reduction':
                        from fault_injection.b3.bindings.router import verify_group as validate_group
                    elif name==VOCAB_NAME:
                        from fault_injection.b3.service_vocabulary_group import validate_group
                    elif name==SAMPLING_NAME:
                        from fault_injection.b3.service_sampling_site import validate_group
                    elif name in (NONFINITE_NAME,FP16_RANGE):
                        from fault_injection.b3.service_nonfinite_group import validate_group
                    elif name==TP_NAME:
                        from fault_injection.b3.service_tp_site import validate_group
                    elif name in (MASS_NAME,QUERY_TILING):
                        from fault_injection.b3.service_replay_site import validate_group
                    elif name==DESTINATION_NAME:
                        from fault_injection.b3.service_destination_group import validate_group
                    elif name==RANGE_NAME:
                        from fault_injection.b3.service_matmul_site import validate_group
                    else:
                        from fault_injection.b3.service_reduction_site import validate_group
                    try:
                        if len(teams) > 1 or name==SAMPLING_NAME and getattr(self,'front',{}).get('independent'):
                            # Every shard proof uses the local ordered TP domain.
                            groups = [self.groups[i] for i in range(self.front['dp'])]
                            check(tuple(r for tp in groups for r in tp)==self.members and
                                  all(s.get('branch')==sites[0].get('branch') for s in sites),
                                  'SAMPLER_ENGINE_DRIFT')
                            for tp in groups:
                                validate_group([group[str(r)] for r in tp],tp,RECIPES[name])
                        else:
                            validate_group(sites,self.members,RECIPES[name])
                    except (KeyError, TypeError, IndexError, ValueError, RuntimeError) as exc:
                        reason={VOCAB_NAME:'VOCAB_ADMISSION:',NONFINITE_NAME:'NONFINITE_ADMISSION:',FP16_RANGE:'NONFINITE_ADMISSION:',
                                TP_NAME:'TP_ADMISSION:',MASS_NAME:'MASS_ADMISSION:',QUERY_TILING:'TILING_ADMISSION:',DESTINATION_NAME:'DESTINATION_ADMISSION:',RANGE_NAME:'RANGE_ADMISSION:',ORDER_NAME:'ORDER_ADMISSION:',SAMPLING_NAME:'SAMPLER_ADMISSION:'}[name]
                        result[name] = dict(reason=reason+str(exc)[:144], discovery=group)
                        continue
                result[name] = dict(site=sites[0]['site'], permit=sites[0]['permit'], discovery=group)
        return result

    def environment(self, name, site):
        return dict(state='available_unvalidated' if site.get('site') else 'unavailable',
                    reason=site.get('reason'), qualification_granted=False,
                    environment_sha256=fingerprint(dict(name=name, site=site.get('site'),
                        ranks=self.identity, recipe=site_recipe(self,name,self.identity[0],site))))

    def metadata(self, x, name, site):
        from .b3_display import bound_locations
        supported = 'site' in site
        locations = (dict(site,discovery=getattr(self,'active_discovery',None) or {})
                     if site is self.current else site)
        local=(locations.get('discovery') or {}).get(str(x.get('rank')),{})
        audit={k:local[k] for k in ('streamed_before',) if k in local}
        dispatch=local.get('dispatch') or {}
        audit.update({k:dispatch[k] for k in ('tied_embedding','shared_weight_references') if k in dispatch})
        return dict(supported=supported, recipe=site_recipe(self,name,x,site), reason=site.get('reason'), **audit,
                    targets=bound_locations(locations, x.get('rank')),
                    environment=catalogue_environment(self, name, site))

    async def inspect(self, action, payload):
        name = payload.get('name')
        reason = None
        if action == 'inspect' and name not in bound_recipes(self):
            reason = unbound_reason(name)
            if not reason:
                return reject('SERVICE_RECIPE_NOT_BOUND')
        result = []
        if action == 'status':
            rows = await self.rpc('status')
            check(checked(rows, self.members), 'SERVICE_STATUS_FAILED')
            sites = {}
        elif reason:
            sites = {name: dict(reason=reason, inapplicable=True)}
        else:
            names = list(bound_recipes(self)) if action == 'list' else [name]
            lookup = getattr(self, 'catalogue_sites', None)
            if lookup is None:
                sites = await self.resolve(names)
            else:
                sites = await lookup(names, targeted=action == 'inspect')
        for index, x in enumerate(self.identity):
            if action == 'list':
                v = dict(recipes={n: self.metadata(x, n, sites[n]) for n in bound_recipes(self)})
            elif action == 'inspect':
                v = self.metadata(x, name, sites[name])
            else:
                item = rows[index]
                active = self.current
                expected = list(active['key']) if active else []
                check(list(item['binding'] or []) == expected, 'SERVICE_STATUS_MISMATCH')
                report = item['report']
                counts = report.get('attempts', {})
                v = dict(owner=active['owner'] if active else None,
                         recipe=site_recipe(self,active['name'],x,active) if active else {},
                         report=report, trace=item['trace'],
                         request_count=self.completed, frame_count=report.get('steps', 0),
                         targets=[dict(name=active['site'], applied=counts.get('hits', 0),
                                       failed=counts.get('failed', 0)+report.get('rejected', 0))] if active else [])
            result.append(dict(rank=x['rank'], ok=True, value=v))
        if action == 'inspect':
            environment = result[0]['value']['environment']
        elif action == 'list' and self.current and self.current['name'] in sites:
            environment = result[0]['value']['recipes'][self.current['name']]['environment']
        else:
            environment = (catalogue_environment(self,self.current['name'],self.current) if self.current
                           else dict(state='unknown', qualification_granted=False))
        details = dict(supported=False, reason=reason, state_unchanged=True) if reason else {}
        if action == 'status' and settings() and SAMPLING_NAME in bound_recipes(self):
            from .b3_public_names import sampling_choice
            details['applicable_sampler'] = sampling_choice([recipe(SAMPLING_NAME, x) for x in self.identity])
        return dict(exit_code=0, ranks=result, identity=self.identity, sites=sites, active_key=self.current, **details,
                    environment=environment,
                    service=self.service, inflight=self.gate.inflight,
                    qualification_granted=False)

    async def command(self, action, payload):
        async with self.lock:
            if self.gate.quarantined:
                return self.failure
            if getattr(self.gate,'draining',None) is not None:
                return reject('SERVICE_TRAFFIC_BUSY')
            if not isinstance(payload, dict):
                return reject('SERVICE_PAYLOAD')
            if action in ('enable', 'list', 'inspect') and getattr(self, '_effect_key', None) is not None:
                return reject('SERVICE_EFFECT_ACTIVE')
            if action in ('list', 'inspect', 'status'):
                try:
                    return await self.inspect(action, payload)
                except Exception as exc:
                    return dict(exit_code=5, code=str(exc)[:256], status_unknown=True)
            enable = action == 'enable'
            if enable:
                if self.current:
                    return reject('SERVICE_ALREADY_ACTIVE')
                allowed={'owner', 'name', 'target_filter'}
                persistent = False
                if settings():
                    from fault_injection.b3.service_persistent_spec import PERSISTENT_NAMES
                    from fault_injection.b3.service_catalogue import EXPERT_BIT
                    persistent = payload.get('name') in (*PERSISTENT_NAMES, EXPERT_BIT, VOCAB_NAME)
                    if persistent:
                        allowed.add('allow_restart')
                if payload.get('name')==SAMPLING_NAME:
                    allowed.add('sampling')
                if (set(payload) - allowed or type(payload.get('name')) is not str
                        or type(payload.get('owner')) is not str or not payload['owner'].startswith('dcat-')
                        or len(payload['owner']) != 37):
                    return reject('SERVICE_RECIPE_OR_OWNER')
                name, owner = payload['name'], payload['owner']
                if name not in bound_recipes(self):
                    reason = unbound_reason(name)
                    if reason:
                        return reject('SERVICE_ITEM_INAPPLICABLE', reason=reason)
                    return reject('SERVICE_RECIPE_OR_OWNER')
                if name==SAMPLING_NAME:
                    # Bind the requested cause under the same lock as activation.
                    # A prior inspect or an environment variable cannot prove it.
                    from .b3_public_names import sampling_choice
                    members=[recipe(name,x) for x in self.identity]
                    actual=sampling_choice(members)
                    if (not actual or tuple(x['rank'] for x in self.identity)!=tuple(self.members)
                            or len(set(self.members))!=len(self.members)):
                        return reject('SERVICE_SAMPLER_UNRESOLVED')
                    expected={k:members[0][k] for k in ('primitive_id','semantic_version','mode')}
                    if payload.get('sampling')!=expected:
                        return reject('SERVICE_SAMPLER_MISMATCH',applicable_command=actual)
                try:
                    selected = (await self.resolve([name]))[name]
                except Exception as error:
                    return reject('SERVICE_SELECTION_UNPROVEN', reason=str(error)[:256])
                if 'site' not in selected:
                    if persistent and selected.get('recovery') == 'RESTART_REQUIRED':
                        reason = 'EP_PACKED_WRITER_UNAVAILABLE'
                        return reject(reason, recovery='RESTART_REQUIRED', discovery=selected['discovery'])
                    return reject('SERVICE_ITEM_INAPPLICABLE', reason=selected['reason'])
                site = selected['site']
                if persistent:
                    from fault_injection.b3.bindings.single import authorize
                    try:
                        recovery = authorize(list(selected['discovery'].values()), payload.get('allow_restart', False))
                    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                        return reject(str(exc), recovery='RESTART_REQUIRED')
                if 'target_filter' in payload:
                    try:
                        if payload['target_filter'] is None:
                            raise ValueError('B3_TARGET_FILTER_FIELDS')
                        # A verified multi-site selection must match in full. A
                        # wildcard display name cannot prove an explicit layer.
                        paths = selected.get('bound_paths', (site,))
                        if not paths or len(select([(p,None) for p in paths],
                                                   payload['target_filter'])) != len(paths):
                            raise ValueError('SERVICE_PARTIAL_SELECTION')
                    except ValueError as exc:
                        return reject(str(exc), site=site)
                self.generation += 1
            elif action == 'clean':
                if not self.current or payload != {'expected': self.current}:
                    return reject('SERVICE_CLEAN_GENERATION_MISMATCH')
                name, owner, site = self.current['name'], self.current['owner'], self.current['site']
            else:
                return reject('SERVICE_COMMAND')
            ctx = Transition(self.service, self.generation, owner, self.members, self.prefix, True,
                             False, 'enable' if enable else 'disable')
            evidence = dict(started_inflight=self.gate.inflight, stamp=ctx.stamp(), name=name, site=site)
            if enable and persistent:
                evidence.update(recovery=recovery, restart_authorized=recovery == 'RESTART_REQUIRED')
            if enable and name==SAMPLING_NAME:
                evidence.update(sampling=expected,sampling_command=actual)
            if enable:
                evidence['permit'] = selected['permit']
                evidence['discovery'] = selected['discovery']
            if grouped_recipe(self,name):
                evidence['readers']=(selected if enable else self.pinned)['readers']
            # Disable has no new discovery. Its only authoritative recipe
            # belongs to the live owner, which switch releases on success.
            # Resolve it before the transition, while holding the same lock.
            route_environment=None
            if routing_recipe(self,name) or getattr(self,'resident',False):
                route_environment=self.environment(name,selected if enable else self.current)
            start = time.monotonic()
            try:
                from fault_injection.b3.service_catalogue import mutation_timeout
                timeout = mutation_timeout(name, self.timeout, native=settings() is not None)
                reply = await asyncio.wait_for(self.switch(ctx, name, evidence, start), timeout)
            except asyncio.TimeoutError:
                if self.gate.quarantined:
                    return self.failure
                reply = reject('SERVICE_INGRESS_DRAIN_TIMEOUT')
            reply.update(elapsed_seconds=time.monotonic()-start, evidence=evidence,
                         environment=(route_environment if route_environment is not None
                                      else self.environment(name, evidence)),
                         qualification_granted=False)
            if enable and persistent:
                reply['recovery'] = recovery
            return reply

    async def switch(self, ctx, name, evidence, start):
        async with self.gate.control():
            evidence['ingress_wait'] = time.monotonic()-start
            token = secrets.token_hex(16)
            try:
                acquired = await boundary(self.engine, 'acquire', token)
                if acquired is False:
                    return reject('SERVICE_FOREIGN_PAUSE', service_healthy=False)
                check(acquired is None, 'SERVICE_ACQUIRE_UNPROVEN')
                enable = ctx.action == 'enable'
                async def proof(stage, rows):
                    evidence[stage] = await fence(self.engine, self.gate, ctx, token, stage, rows)
                    if name in PATCH_NAMES and stage in ('drained','applied','rolled_back'):
                        from .service_encoder import encoder_fence
                        evidence[stage]['encoder'] = await encoder_fence(
                            self.engine,self.rpc,ctx,token,stage,name,self.identity[0]['runtime']['model_role'])
                async def apply(stage):
                    rows = await self.rpc(stage, stamp=ctx.stamp(), name=name, site=evidence['site'],
                                          permit=evidence.get('permit'))
                    if not checked(rows, self.members):
                        evidence['first_refusal'] = rows
                        raise ValueError('SERVICE_' + stage.upper() + '_REFUSED')
                    await proof(stage, rows)
                    return rows

                try:
                    await apply('drained')
                    result = await apply('applied')
                except ValueError as error:
                    # Owner-scoped removal after a *returned* refusal only.
                    # An RPC timeout is ambiguous, and a failed clean is never retried here.
                    if not enable or 'first_refusal' not in evidence:
                        raise
                    await apply('no_write' if 'drained' not in evidence else 'rolled_back')
                    reply = dict(exit_code=4, code=str(error), recovery_proven=True)
                else:
                    key = [self.service, ctx.owner, ctx.generation, name]
                    self.current = dict(name=name, owner=ctx.owner, key=key, site=evidence["site"]) if enable else None
                    self.completed = 0
                    reply = dict(exit_code=0, ranks=result, recovery_proven=not enable,
                                 active_key=self.current)
                check(await boundary(self.engine, 'release', token) is True, 'SERVICE_RESUME_FAILED')
                return reply
            except BaseException as exc:
                self.gate.quarantined = True
                self.failure = dict(exit_code=5, recovery_required=True,
                                    code='服务已隔离，请重启专用实例。' + type(exc).__name__ + ' ' + str(exc)[:200],
                                    evidence=evidence)
                if not isinstance(exc, Exception):
                    raise
                return self.failure
