"""Live quant.apply observations, separate from the unchanged fault handlers.

It temporarily observes the runtime-owned apply wrapper and restores that exact
object before any control operation may use the resulting report.
"""
import hashlib
import copy
import inspect
import pathlib

import torch

from .contract_observer import _ABSENT
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current, require, ZERO
from .module_contracts import ModuleContracts, function_identity
from .quant_contract_join import DQ, QMM, review_float_pages, quant_rules
from .quant_contract_observer import QuantObserver


def definitions():
    return {n: r for n, r in REGISTRY['recipes'].items() if 'C04' in r['required_contract_ids']
            and n not in ('b3.row39.accumulation_range', 'b3.row20.input_buffer_swap')}


class QuantContracts(ModuleContracts):
    def begin(self, phase):
        r = self.runtime
        require(phase in ('baseline', 'fault', 'restored'), 'QUANT_CAPTURE_PHASE')
        require(self.observer is None and not r.in_step, 'QUANT_CAPTURE_BUSY')
        require(r.module_contracts.observer is None, 'QUANT_OTHER_OBSERVER_ACTIVE')
        require(r.parameter_contracts.observer is None, 'QUANT_PARAMETER_OBSERVER_ACTIVE')
        require((r.owner is not None) == (phase == 'fault'), 'QUANT_CAPTURE_OWNER_PHASE')
        current(r)
        require(not r.audit()['recovery_required'], 'QUANT_RECOVERY_REQUIRED')
        self.counts_before = r.counts.detach().cpu().clone() if phase == 'fault' else None
        self.handler = r.recipe['handler'] if phase == 'fault' else None
        self.group = group_identity(r)
        chosen = definitions()
        self.recipe_name = r.recipe['name'] if phase == 'fault' else None
        self.active_sites = sorted(r.indices) if phase == 'fault' else []
        if phase == 'fault':
            require(self.recipe_name in chosen, 'QUANT_CAPTURE_RECIPE_OUTSIDE_SCOPE')
            chosen = {self.recipe_name: chosen[self.recipe_name]}
        roles, modules = {}, {}
        for name, definition in chosen.items():
            pairs = r.target_cache.get(name, [])
            for role in definition['roles']:
                if pairs:
                    sites = [site for site, _ in pairs]
                    require(role not in roles or roles[role] == sites, 'QUANT_ROLE_TARGETS_DIVERGED')
                    roles[role] = sites
                    modules.update(pairs)
        require(modules, 'QUANT_CAPTURE_NO_TARGETS')
        require(phase != 'fault' or set(modules) == set(self.active_sites), 'QUANT_ACTIVE_TARGETS_DIVERGED')
        self.refs, self.sources, self.role_sites, self.phase = [], {}, roles, phase
        schemes = {}
        for site, module in modules.items():
            refs, sources = function_identity(module)
            scheme = module.quant_method.quant_method
            original = scheme.apply
            require(any(obj is scheme and name == 'apply' and fn is original
                        for obj, name, fn in r.permanent_bindings), 'QUANT_APPLY_NOT_RUNTIME_OWNED')
            declared = inspect.getattr_static(type(scheme), 'apply', None)
            require(inspect.isfunction(declared), 'QUANT_APPLY_DECLARATION_REQUIRED')
            require(id(scheme) not in schemes, 'QUANT_SHARED_SCHEME_REFUSED')
            schemes[id(scheme)] = (site, module, scheme, original, inspect.signature(declared))
            refs += [(scheme, 'apply', original, None), (type(scheme), 'apply', declared, None)]
            for label, fn in (('owned_apply', original), ('declared_apply', declared)):
                path = inspect.getsourcefile(fn)
                require(path and pathlib.Path(path).is_file(), 'QUANT_APPLY_SOURCE_REQUIRED')
                sources.append(dict(name=label, module=fn.__module__, qualname=fn.__qualname__,
                    source_path=path, source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
            self.refs.extend(refs)
            self.sources[site] = sources
        o = QuantObserver(r.model, r.runner, rank=r.rank, max_events=100000, max_bytes=128*1024*1024)
        self.observer = o
        try:
            for site, module, scheme, original, signature in schemes.values():
                self._observe_apply(o, site, module, scheme, original, signature)
            o.installed = True
        except BaseException:
            o.remove()
            self.observer = None
            raise
        return dict(rank=r.rank, phase=phase, sites=len(modules), roles=roles, capture_id=o.capture_id)

    @staticmethod
    def _observe_apply(o, site, module, scheme, original, signature):
        old = vars(scheme).get('apply', _ABSENT)

        def observed(layer, x, *args, **kwargs):
            if not getattr(o.local, 'depth', 0):
                return original(layer, x, *args, **kwargs)
            call_id = o.next_id()
            stack = o.local.modules
            stack.append(site)
            try:
                try:
                    bound = signature.bind(scheme, layer, x, *args, **kwargs)
                    bound.apply_defaults()
                    values = bound.arguments
                    float_input = isinstance(x, torch.Tensor)
                    o.append(dict(kind='quant_apply_begin', frame=o.local.frame, site=site, apply_call_id=call_id,
                        layer_is_target=layer is module, input_kind='float' if float_input else 'prepared_or_unknown',
                        inputs=dict(x=o.values(x), weight=o.values(module.weight),
                                    weight_scale=o.values(module.weight_scale), bias=o.values(values.get('bias'))),
                        actual_tp_rank=values.get('tp_rank'),
                        valid_tokens=sum(o.local.scheduled.values()) if o.local.scheduled else None))
                    if not float_input:
                        o.capture_error('QUANT_PREPARED_PRODUCER_CAPTURE_PENDING')
                except Exception as error:
                    o.capture_error('QUANT_APPLY_INPUT_METADATA:' + type(error).__name__)
                # Exactly one original call; metadata failures do not replay
                # operators or alter their return value.
                result = original(layer, x, *args, **kwargs)
                try:
                    o.append(dict(kind='quant_apply_end', frame=o.local.frame, site=site,
                        apply_call_id=call_id, outputs=o.values(result),
                        return_kind='tensor' if isinstance(result, torch.Tensor) else type(result).__name__))
                    o.append(dict(kind='module_output', frame=o.local.frame, site=site,
                        apply_call_id=call_id, outputs=o.values(result)))
                except Exception as error:
                    o.capture_error('QUANT_APPLY_OUTPUT_METADATA:' + type(error).__name__)
                return result
            finally:
                if not stack or stack.pop() != site:
                    o.capture_error('QUANT_APPLY_STACK_CHANGED')

        setattr(scheme, 'apply', observed)
        o.pins.append((scheme, 'apply', old, observed))

    def stop(self):
        report = super().stop()
        report['schema'] = 'dcat.quant-contract-observation.v1'
        report['source_rules_sha256'] = fingerprint([vars(rule) for rule in quant_rules()])
        report['tp_group'] = self.group
        report['handler'] = self.handler
        report['counter_delta'] = None
        if self.phase == 'fault':
            delta = self.runtime.counts.detach().cpu() - self.counts_before
            report['counter_delta'] = {site: delta[index].tolist() for site, index in self.runtime.indices.items()}
        report['sha256'] = fingerprint({k: v for k, v in report.items() if k != 'sha256'})
        return report


def group_identity(runtime):
    group = runtime.comm_group
    require(group is not None and tuple(group.ranks) == runtime.group.members and
            group.rank_in_group == runtime.group.local_rank and isinstance(group.unique_name, str) and
            bool(group.unique_name), 'QUANT_ACTUAL_TP_GROUP_REQUIRED')
    return dict(name=group.unique_name, members=list(group.ranks), local_rank=group.rank_in_group)


def review(report):
    require(report.get('sha256') == fingerprint({k:v for k,v in report.items() if k != 'sha256'}), 'QUANT_REPORT_SHA')
    require(report['complete'] and not report['errors'], 'QUANT_CAPTURE_INCOMPLETE')
    sites = {site for paths in report['roles'].values() for site in paths}
    require(sites, 'QUANT_CAPTURE_TARGETS_REQUIRED')
    handler = None
    if report['phase'] == 'fault':
        from .recipes import RECIPES
        name = report['recipe_name']
        require(name in definitions() and set(report['roles']) == set(definitions()[name]['roles']) and
                sites == set(report['active_sites']), 'QUANT_FAULT_SCOPE_UNPROVEN')
        handler = RECIPES[name]['handler']
        require(report['handler'] == handler, 'QUANT_FAULT_HANDLER_CHANGED')
        delta = report.get('counter_delta')
        # The unchanged handler checks the actual private DQ/QMM pair before
        # every counted consumption. Require its per-capture counters as well
        # as complete operator operands; a shape-only join is not enough.
        require(isinstance(delta, dict) and set(delta) == sites and all(
            len(row) >= 3 and row[0] == row[1] > 0 and row[2] == 0 for row in delta.values()),
            'QUANT_ACTUAL_PAIR_GUARD_OR_CONSUMPTION_FAILED')
    group = report['tp_group']
    require(group['members'] == report['members'] and group['members'][group['local_rank']] == report['rank'],
            'QUANT_REPORT_TP_GROUP_CHANGED')
    proof = review_float_pages(report['pages'], sites, handler=handler, group_name=group['name'])
    proof['counter_delta'] = report.get('counter_delta')
    proof['frames'] = [dict(frame=event['frame'],scheduler_notices=event['scheduler_notices'])
                       for page in report['pages'] for event in page['events'] if event['kind'] == 'frame_begin']
    proof['frame_sha256'] = fingerprint(proof['frames'])
    return proof


def bind(runtime):
    q, store = runtime.quant_contracts, runtime.contract_store
    reason, result, records = None, None, {}
    try:
        require(runtime.owner is None and not runtime.in_step and q.observer is None, 'QUANT_BIND_IDLE_REQUIRED')
        require(store.foundation()['status'] == 'PASS' and store.bindings['C02']['status'] == 'PASS', 'QUANT_FOUNDATION_AND_NUMERIC_REQUIRED')
        current(runtime);q.check_current(bound=False)
        require(q.last_report is not None and q.last_report['phase'] == 'baseline', 'QUANT_BASELINE_CAPTURE_REQUIRED')
        require(group_identity(runtime) == q.last_report['tp_group'], 'QUANT_LIVE_GROUP_CHANGED')
        result = review(q.last_report)
        audit = runtime.audit()
        require(not audit['recovery_required'] and all(audit[k] == 0 for k in ZERO), 'QUANT_BIND_AUDIT_NONZERO')
        evidence = dict(inputs=[result['frame_sha256']], outputs=[q.last_report['sha256']],
            consumer=[fingerprint(result)], recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],
            invalidation=[fingerprint(q.sources),fingerprint(dict(boot=runtime.boot_id,identity=store.identity))])
        sites = sorted({p['site'] for p in result['pairs']})
        for cid in ('C04','C05','C07'):
            records[cid] = dict(status='PASS',layer=REGISTRY['contracts'][cid]['fixed_layer'],
                deployment_sha256=store.identity,boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],
                proofs=evidence,source_identity_sha256=fingerprint(q.sources),
                sites=[dict(site_id=site,evidence_sha256=[fingerprint([p for p in result['pairs'] if p['site']==site])]) for site in sites],
                evidence=dict(observation_sha256=q.last_report['sha256'],branch='float',C06_observed=False),
                qualification_granted=False,mutation_recovery_tested=False)
        trial = copy.deepcopy(store)
        for cid,row in records.items():trial.record(cid,row)
    except (ValueError,KeyError,TypeError,OSError,AttributeError) as error:
        reason = str(error) or type(error).__name__
    rows = runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        frames=None if result is None else result['frame_sha256'],roles=fingerprint(q.role_sites),sources=fingerprint(q.sources),
        group_name=None if q.last_report is None else q.last_report['tp_group']['name']))
    require(len(rows)==len(runtime.group.members) and {x.get('rank') for x in rows}==set(runtime.group.members) and
            all(x.get('members')==list(runtime.group.members) and x.get('reason') is None for x in rows) and
            all(len({x.get(k) for x in rows})==1 for k in ('frames','roles','sources','group_name')),
            'QUANT_ALL_RANK_BINDING_REFUSED:'+str(rows))
    for cid,row in records.items():store.record(cid,row)
    for role,sites in q.role_sites.items():
        store.record_role(role,sites=sites,proof_sha256=[q.last_report['sha256'],fingerprint(result)])
    for name,definition in definitions().items():
        if all(role in q.role_sites for role in definition['roles']):
            store.select_branch(name,'prepared_branch_only',[],[fingerprint(result)])
    q.bound_refs=list(q.refs);q.bound_sources=copy.deepcopy(q.sources);q.bound_group=group_identity(runtime)
    return dict(rank=runtime.rank,bound_contracts=sum(v['status']=='PASS' for v in store.bindings.values()),
                bindings={c:store.bindings[c] for c in records},C06_observed=False,qualification_granted=False)


def check_bound(runtime):
    store=runtime.contract_store
    if any(store.bindings[c]['status']=='PASS' for c in ('C04','C05','C07')):
        try:
            runtime.quant_contracts.check_current()
            require(group_identity(runtime)==runtime.quant_contracts.bound_group,'QUANT_BOUND_GROUP_CHANGED')
        except Exception as error:
            for cid in ('C04','C05','C07'):store.observe_failure(cid,str(error) or type(error).__name__)
            for role in runtime.quant_contracts.role_sites:store.roles.pop(role,None)
            raise
