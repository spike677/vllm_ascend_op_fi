"""C24 actual TP entry. Native HCCL C25 is deliberately a separate binding."""
import ast
import copy
import hashlib
import inspect
import pathlib

import torch

from .communication import actual
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current, require, ZERO
from .module_contracts import ModuleContracts
from .sampling_contracts import method_body
from .collective_contract_observer import CollectiveObserver
from .collective_contract_join import review_pages
from .collective_reference import observe_policy, classify, fixture, reference

NAME = 'b3.row38.communication_quant.entry'


def backend(runtime):
    group = actual(runtime); wrapper = group.all_reduce
    require(group is runtime.comm_group and any(obj is group and name == 'all_reduce' and fn is wrapper
        for obj, name, fn in runtime.permanent_bindings), 'COLLECTIVE_OWNED_ENTRY_REQUIRED')
    values = dict(zip(wrapper.__code__.co_freevars, (c.cell_contents for c in wrapper.__closure__ or ())))
    original = values.get('original')
    require(values.get('runtime') is runtime and inspect.ismethod(original) and original.__self__ is group
        and original.__func__ is inspect.getattr_static(type(group), 'all_reduce'), 'COLLECTIVE_ORIGINAL_UNPROVEN')
    communicator = group.device_communicator.all_reduce
    require(inspect.ismethod(communicator) and communicator.__self__ is group.device_communicator
        and communicator.__func__ is inspect.getattr_static(type(group.device_communicator), 'all_reduce'), 'COLLECTIVE_COMMUNICATOR_BINDING')
    # This candidate supports only the actually installed synchronous SUM path.
    expected = ast.dump(ast.parse('dist.all_reduce(input_, group=self.device_group)\nreturn input_'), include_attributes=False)
    require(method_body(communicator) == expected, 'COLLECTIVE_COMMUNICATOR_BRANCH_UNOBSERVED')
    require(group.device_communicator.device_group is group.device_group
        and tuple(torch.distributed.get_process_group_ranks(group.device_group)) == runtime.group.members,
        'COLLECTIVE_ACTUAL_PROCESS_GROUP')
    distributed = inspect.unwrap(torch.distributed.all_reduce)
    require(inspect.isfunction(distributed) and distributed.__name__ == 'all_reduce', 'COLLECTIVE_DISTRIBUTED_CALLABLE')
    return group, wrapper, original, communicator, distributed


class CollectiveContracts(ModuleContracts):
    def begin(self, phase):
        r = self.runtime; current(r)
        require(phase in ('baseline','fault','restored') and (r.owner is not None) == (phase == 'fault'), 'COLLECTIVE_CAPTURE_PHASE')
        require(not r.in_step and all(getattr(r, n).observer is None for n in
            ('module_contracts','quant_contracts','parameter_contracts','logits_contracts','vision_contracts','rope_contracts','sampling_contracts','collective_contracts')),
            'COLLECTIVE_CAPTURE_BUSY')
        require(not r.audit()['recovery_required'], 'COLLECTIVE_RECOVERY_REQUIRED')
        self.phase = phase; self.recipe_name = r.recipe['name'] if phase == 'fault' else None
        require(phase != 'fault' or self.recipe_name == NAME, 'COLLECTIVE_FAULT_SCOPE')
        pairs = r.target_cache.get(NAME, [])
        require(len(pairs) == 1 and pairs[0] == ('@tp', r.comm_group), 'COLLECTIVE_TARGET_REQUIRED')
        self.role_sites = {'tp.entry':['@tp']}; self.active_sites = sorted(r.indices) if phase == 'fault' else []
        self.backend = backend(r); group, wrapper, original, communicator, distributed = self.backend
        self.refs = []; sources = []
        import vllm.distributed.parallel_state as ps
        require(ps._groups[group.unique_name]() is group, 'COLLECTIVE_CUSTOM_GROUP_LOOKUP')
        for obj, name in ((group,'all_reduce'),(group,'_all_reduce_out_place'),(group.device_communicator,'all_reduce'),
                (torch.distributed,'all_reduce'),(ps,'all_reduce')):
            fn = getattr(obj, name); target = getattr(fn,'__func__',fn)
            self.refs.append((obj,name,target,getattr(fn,'__self__',None)))
            path = inspect.getsourcefile(target); require(path, 'COLLECTIVE_SOURCE_REQUIRED')
            sources.append(dict(source_path=path,source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
        self.sources = {'@tp':sources}
        self.context = dict(members=list(group.ranks),group_name=group.unique_name,custom_op=bool(group.use_custom_op_call))
        self.round_observation = observe_policy(r.model_device)
        self.observer = CollectiveObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        self.observer.configure(*self.backend,phase == 'fault',custom=ps.all_reduce,
            reference_policy=self.round_observation['policy'])
        return dict(rank=r.rank,phase=phase,roles=self.role_sites,capture_id=self.observer.capture_id)

    def stop(self):
        report = super().stop(); r = self.runtime
        report.update(schema='dcat.collective-contract-observation.v1',context=self.context,round_observation=self.round_observation,
            counts=None if self.phase != 'fault' else {s:r.counts[i].detach().cpu().tolist() for s,i in r.indices.items()})
        report['sha256'] = fingerprint({k:v for k,v in report.items() if k != 'sha256'})
        return report

    def check_current(self, *, bound=True):
        refs = self.bound_refs if bound else self.refs; sources = self.bound_sources if bound else self.sources
        require(refs and sources, 'COLLECTIVE_REFERENCES_REQUIRED')
        now = backend(self.runtime)
        require(all(getattr(a,'__func__',a) is getattr(b,'__func__',b)
            and getattr(a,'__self__',None) is getattr(b,'__self__',None) for a,b in zip(now,self.backend)), 'COLLECTIVE_BACKEND_CHANGED')
        require(dict(members=list(now[0].ranks),group_name=now[0].unique_name,custom_op=bool(now[0].use_custom_op_call)) == self.context,
            'COLLECTIVE_CONTEXT_CHANGED')
        for obj,name,target,owner in refs:
            fn = getattr(obj,name)
            require(getattr(fn,'__func__',fn) is target and getattr(fn,'__self__',None) is owner, 'COLLECTIVE_CALLABLE_CHANGED')
        for rows in sources.values():
            for row in rows:
                require(hashlib.sha256(pathlib.Path(row['source_path']).read_bytes()).hexdigest() == row['source_sha256'], 'COLLECTIVE_SOURCE_CHANGED')


def review(report):
    require(report['sha256'] == fingerprint({k:v for k,v in report.items() if k != 'sha256'}), 'COLLECTIVE_REPORT_SHA')
    require(report['complete'] and not report['errors'], 'COLLECTIVE_CAPTURE_INCOMPLETE')
    observed=report['round_observation']
    require(observed==classify(fixture(),reference(fixture(),observed['policy'])), 'COLLECTIVE_ROUND_OBSERVATION_JOIN')
    proof = review_pages(report['pages'], report['phase'] == 'fault')
    require(all(x['members'] == report['context']['members'] and x['group_name'] == report['context']['group_name']
        and x['custom_op'] == report['context']['custom_op'] for x in proof['calls']), 'COLLECTIVE_CONTEXT_JOIN')
    if report['phase'] == 'fault':
        require(report['recipe_name'] == NAME and report['active_sites'] == ['@tp'], 'COLLECTIVE_FAULT_TARGET')
        require(report['counts'] and all(c[0] == c[1] > 0 and c[2] == 0 for c in report['counts'].values()), 'COLLECTIVE_FAULT_COUNTS')
    return proof


def bind(runtime):
    p = runtime.collective_contracts; store = runtime.contract_store; reason = None; proof = None; record = None
    try:
        require(runtime.owner is None and not runtime.in_step, 'COLLECTIVE_BIND_IDLE'); current(runtime); p.check_current(bound=False)
        require(store.foundation()['status'] == 'PASS' and p.last_report and p.last_report['phase'] == 'baseline', 'COLLECTIVE_BASELINE_REQUIRED')
        proof = review(p.last_report); audit = runtime.audit()
        require(not audit['recovery_required'] and all(audit[k] == 0 for k in ZERO), 'COLLECTIVE_BIND_AUDIT_NONZERO')
        evidence = dict(inputs=[proof['frame_sha256'],p.round_observation['sha256']],outputs=[p.last_report['sha256']],consumer=[proof['sha256']],
            recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],invalidation=[fingerprint(p.sources)])
        record = dict(status='PASS',layer=REGISTRY['contracts']['C24']['fixed_layer'],deployment_sha256=store.identity,
            boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],proofs=evidence,source_identity_sha256=fingerprint(p.sources),
            sites=[dict(site_id='@tp',evidence_sha256=[proof['sha256']])],mutation_recovery_tested=False,qualification_granted=False)
        copy.deepcopy(store).record('C24',record)
    except Exception as error:
        reason = str(error) or type(error).__name__
    rows = runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        frames=None if proof is None else proof['frame_sha256'],sources=fingerprint(p.sources),
        round_policy=None if proof is None else p.round_observation['sha256']))
    require(len(rows) == len(runtime.group.members) and {x['rank'] for x in rows} == set(runtime.group.members)
        and all(x['reason'] is None and x['members'] == list(runtime.group.members) for x in rows)
        and all(len({x[k] for x in rows}) == 1 for k in ('frames','sources','round_policy')), 'COLLECTIVE_ALL_RANK_BINDING_REFUSED:' + str(rows))
    store.record('C24',record); p.bound_refs = list(p.refs); p.bound_sources = copy.deepcopy(p.sources)
    return dict(rank=runtime.rank,binding=store.bindings['C24'],qualification_granted=False)


def check_bound(runtime):
    store = runtime.contract_store
    if store.bindings['C24']['status'] == 'PASS':
        try:
            runtime.collective_contracts.check_current()
        except Exception as error:
            store.observe_failure('C24',str(error)); raise
