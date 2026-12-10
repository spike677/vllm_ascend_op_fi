"""Current-process C01/C02 observations at the existing module/dispatch layers.

This observer never changes a tensor, installs a fault or accepts external
proofs. Only complete live frames can bind a role. Numeric qualification is a
separate fault/clean/restored check; an observed contract is not an L3 grant.
"""
import contextlib
import copy
import hashlib
import inspect
import pathlib

import torch

from .contract_observer import ReadonlyObserver
from .contract_dataflow import DataflowIndex, SchemaRule
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current, require, ZERO
from .operator_readers import RESIDUAL_ADD_NORM


# Full schemas, including argument roles, are reviewed here. A similarly named
# operator or a different overload does not acquire a numeric-reader role.
RULES = (
    SchemaRule('npu::npu_dynamic_quant(Tensor input, *, Tensor? smooth_scales=None, Tensor? group_index=None, int? dst_type=None, str quant_mode="pertoken", float dst_type_max=0.) -> (Tensor, Tensor)', 'numeric', ('input',)),
    *(SchemaRule(schema, 'numeric', RESIDUAL_ADD_NORM.numeric_arguments) for schema in RESIDUAL_ADD_NORM.schemas),
    # _maybe_chunk_residual_impl only reads x.size(0). Its return belongs to
    # residual, so it cannot propagate x's value or prove its consumption.
    SchemaRule('vllm::maybe_chunk_residual(Tensor x, Tensor residual) -> Tensor', 'metadata', ('x',)),
    SchemaRule('aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor', 'numeric', ('self','other')),
    SchemaRule('aten::mul.Tensor(Tensor self, Tensor other) -> Tensor', 'numeric', ('self','other')),
    SchemaRule('aten::mm(Tensor self, Tensor mat2) -> Tensor', 'numeric', ('self','mat2')),
    SchemaRule('aten::clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor', 'copy', ('self',)),
    SchemaRule('aten::_to_copy(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool non_blocking=False, MemoryFormat? memory_format=None) -> Tensor', 'copy', ('self',)),
    SchemaRule('aten::view(Tensor(a) self, SymInt[] size) -> Tensor(a)', 'alias', ('self',)),
)


def c01_recipes():
    return {n:r for n,r in REGISTRY['recipes'].items() if 'C01' in r['required_contract_ids']}


def function_identity(module):
    """Keep callable objects live for invalidation, export only their identity."""
    refs, rows = [], []
    for name in ('forward','_forward_method','forward_oot'):
        fn = getattr(module, name, None)
        if not callable(fn):
            continue
        target = getattr(fn, '__func__', fn)
        path = inspect.getsourcefile(target)
        require(path and pathlib.Path(path).is_file(), 'MODULE_CONTRACT_SOURCE_REQUIRED')
        refs.append((module,name,target,getattr(fn,'__self__',None)))
        rows.append(dict(name=name,module=getattr(target,'__module__',None),
            qualname=getattr(target,'__qualname__',None),source_path=path,
            source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
    require(rows, 'MODULE_CONTRACT_CALLABLE_REQUIRED')
    return refs, rows


class ModuleContracts:
    def __init__(self, runtime):
        self.runtime = runtime
        self.observer = None
        self.phase = None
        self.role_sites = {}
        self.refs, self.sources = [], {}
        self.bound_refs, self.bound_sources = [], {}
        self.last_report = None
        self.recipe_name = None
        self.active_sites = []

    def begin(self, phase):
        r = self.runtime
        require(phase in ('baseline','fault','restored'), 'MODULE_CONTRACT_PHASE')
        require(self.observer is None and not r.in_step, 'MODULE_CONTRACT_CAPTURE_BUSY')
        require((r.owner is not None) == (phase == 'fault'), 'MODULE_CONTRACT_OWNER_PHASE')
        if phase != 'fault':
            require(not r.audit()['recovery_required'], 'MODULE_CONTRACT_RECOVERY_REQUIRED')
        current(r)
        roles = {}
        modules = {}
        definitions = c01_recipes()
        self.recipe_name = r.recipe['name'] if phase == 'fault' else None
        self.active_sites = sorted(r.indices) if phase == 'fault' else []
        if phase == 'fault':
            require(self.recipe_name in definitions, 'MODULE_ACTIVE_RECIPE_NOT_C01')
            definitions = {self.recipe_name: definitions[self.recipe_name]}
        for name, definition in definitions.items():
            pairs = r.target_cache.get(name, [])
            for role in definition['roles']:
                # Vision uses a different valid-row contract and is observed
                # in its own B group, never inferred from text execution.
                if role.startswith('vision.'):
                    continue
                if pairs:
                    sites = [site for site,_ in pairs]
                    require(role not in roles or roles[role] == sites, 'MODULE_ROLE_TARGETS_DIVERGED')
                    roles[role] = sites
                    modules.update(pairs)
        require(modules, 'MODULE_CONTRACT_NO_TARGETS')
        if phase == 'fault':
            require(set(modules) == set(self.active_sites), 'MODULE_ACTIVE_TARGETS_DIVERGED')
        self.refs, self.sources = [], {}
        for site, module in modules.items():
            refs, sources = function_identity(module)
            self.refs.extend(refs); self.sources[site] = sources
        self.role_sites = roles
        self.phase = phase
        o = ReadonlyObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        self.observer = o
        try:
            for site,module in modules.items():
                def post(mod,args,output,site=site):
                    if not getattr(o.local,'depth',0):
                        return
                    valid = type(output) is tuple and len(output)>0 or isinstance(output,torch.Tensor)
                    first = output[0] if type(output) is tuple and output else output
                    if not valid or not isinstance(first,torch.Tensor):
                        o.capture_error('MODULE_RETURN_STRUCTURE_UNPROVEN:'+site)
                        return
                    o.append(dict(kind='module_output',frame=o.local.frame,site=site,
                        inputs=o.values(args),outputs=o.values(output),
                        return_kind='tuple' if type(output) is tuple else 'tensor',
                        return_length=len(output) if type(output) is tuple else 1,
                        valid_tokens=sum(o.local.scheduled.values()) if o.local.scheduled else None))
                o.handles.append(module.register_forward_hook(post))
            o.installed = True
        except BaseException:
            o.remove();self.observer=None;raise
        return dict(rank=r.rank,phase=phase,sites=len(modules),roles=roles,capture_id=o.capture_id)

    def scope(self, scheduler):
        if self.observer is None:
            return contextlib.nullcontext()
        return self.observer.scope('execute_model',(scheduler,),{})

    def stop(self):
        o=self.observer
        require(o is not None,'MODULE_CONTRACT_CAPTURE_NOT_STARTED')
        o.remove()
        pages=[o.page(c,256) for c in range(0,len(o.events),256)]
        self.observer=None
        report=dict(schema='dcat.module-contract-observation.v1',rank=self.runtime.rank,
            members=list(self.runtime.group.members),boot_id=self.runtime.boot_id,
            phase=self.phase,roles=self.role_sites,sources=self.sources,pages=pages,
            recipe_name=self.recipe_name,active_sites=self.active_sites,
            source_rules_sha256=fingerprint([vars(rule) for rule in RULES]),
            complete=bool(pages) and not o.errors and not o.truncated,
            errors=o.errors,qualification_granted=False)
        report['sha256']=fingerprint(report)
        self.last_report=report
        return report

    def check_current(self, *, bound=True):
        refs = self.bound_refs if bound else self.refs
        sources = self.bound_sources if bound else self.sources
        require(refs and sources,'MODULE_CONTRACT_LIVE_REFERENCES_MISSING')
        for module,name,target,owner in refs:
            fn=getattr(module,name,None)
            require(getattr(fn,'__func__',fn) is target and getattr(fn,'__self__',None) is owner,
                'MODULE_CONTRACT_CALLABLE_CHANGED')
        checked=set()
        for site, rows in sources.items():
            require(site in self.runtime.modules,'MODULE_CONTRACT_SITE_REMOVED')
            expected=[ref[0] for ref in refs if ref[0] is self.runtime.modules[site]]
            require(expected,'MODULE_CONTRACT_OBJECT_CHANGED')
            for row in rows:
                path=row['source_path']
                if path not in checked:
                    require(hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()==row['source_sha256'],
                        'MODULE_CONTRACT_INSTALLED_SOURCE_CHANGED')
                    checked.add(path)

    def summary(self):
        require(self.last_report is not None,'MODULE_CONTRACT_CAPTURE_NOT_STOPPED')
        report=self.last_report
        return dict({k:v for k,v in report.items() if k!='pages'},
            page_count=len(report['pages']),total_events=sum(len(p['events']) for p in report['pages']))

    def page(self, index):
        require(self.last_report is not None and type(index) is int and
            0 <= index < 512,'MODULE_CONTRACT_PAGE_INDEX')
        if index >= len(self.last_report['pages']):
            return dict(end=True,index=index,page_count=len(self.last_report['pages']),report_sha256=self.last_report['sha256'])
        return self.last_report['pages'][index]


def review(report):
    require(report.get('sha256')==fingerprint({k:v for k,v in report.items() if k!='sha256'}),
        'MODULE_CONTRACT_REPORT_SHA')
    require(report['complete'] and not report['errors'],'MODULE_CONTRACT_INCOMPLETE')
    index=DataflowIndex(report['pages'],RULES)
    sites={site:[] for paths in report['roles'].values() for site in paths}
    if report['phase']=='fault':
        definition=c01_recipes().get(report.get('recipe_name'))
        require(definition is not None and set(report['roles'])==set(definition['roles']) and
            set(sites)==set(report.get('active_sites',[])), 'MODULE_FAULT_SCOPE_UNPROVEN')
    frames=[]
    for e in index.events:
        if e['kind']=='frame_begin':
            notices=e.get('scheduler_notices',[])
            require(len(notices)==1 and notices[0] and all(type(v) is int and v>0 for v in notices[0].values()),
                'MODULE_CONTRACT_VALID_ROWS_UNPROVEN')
            frames.append(dict(frame=e['frame'],scheduled=notices[0]))
        if e['kind']!='module_output' or e['site'] not in sites:
            continue
        t=e['outputs'][0]
        require(len(t['shape'])==2 and t['shape'][0]==e['valid_tokens'] and e['valid_tokens']>0,
            'MODULE_CONTRACT_PADDED_OR_UNKNOWN_ROWS:'+e['site'])
        joined=index.consumers(e['sequence'],stop_at_first_numeric=True)
        require(joined['status']=='OBSERVED','MODULE_CONTRACT_NUMERIC_READ_UNPROVEN:'+e['site']+':'+str(joined['blockers']))
        sites[e['site']].append(dict(producer=e,read=joined))
    require(frames and all(sites.values()),'MODULE_CONTRACT_TARGET_COVERAGE_INCOMPLETE')
    return dict(sites=sites,frames=frames,frame_sha256=fingerprint(frames),
        observed_schemas=sorted({x['read']['consumers'][0]['consumer']['schema'] for calls in sites.values() for x in calls}))


def bind(runtime):
    """No external evidence parameter; every rank reviews its own live capture."""
    m=runtime.module_contracts;store=runtime.contract_store
    reason=None;records={};result=None
    try:
        require(runtime.owner is None and not runtime.in_step,'MODULE_BINDING_REQUIRES_IDLE')
        require(store.foundation()['status']=='PASS','MODULE_FOUNDATION_REQUIRED')
        current(runtime);m.check_current(bound=False)
        require(m.last_report is not None and m.last_report['phase']=='baseline','MODULE_BASELINE_CAPTURE_REQUIRED')
        result=review(m.last_report)
        audit=runtime.audit()
        require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'MODULE_BINDING_AUDIT_NONZERO')
        proof=fingerprint(result)
        evidence=dict(inputs=[fingerprint(result['frames'])],outputs=[m.last_report['sha256']],
            consumer=[proof],recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],
            invalidation=[fingerprint(m.sources),fingerprint(dict(boot=runtime.boot_id,identity=store.identity))])
        for cid in ('C01','C02'):
            records[cid]=dict(status='PASS',layer=REGISTRY['contracts'][cid]['fixed_layer'],
                deployment_sha256=store.identity,boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],
                proofs=evidence,source_identity_sha256=fingerprint(m.sources),
                sites=[dict(site_id=site,evidence_sha256=[fingerprint(calls)]) for site,calls in result['sites'].items()],
                evidence=dict(observation_sha256=m.last_report['sha256'],schemas=result['observed_schemas']),
                qualification_granted=False,mutation_recovery_tested=False)
        trial=copy.deepcopy(store)
        for cid,row in records.items():trial.record(cid,row)
    except (ValueError,KeyError,TypeError,OSError,AttributeError) as error:
        reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        frame_sha256=None if result is None else result['frame_sha256'],
        roles_sha256=fingerprint(m.role_sites),sources_sha256=fingerprint(m.sources),
        schemas_sha256=None if result is None else fingerprint(result['observed_schemas']),boot_id=runtime.boot_id))
    require(len(rows)==len(runtime.group.members) and {x.get('rank') for x in rows}==set(runtime.group.members)
        and all(x.get('members')==list(runtime.group.members) and x.get('reason') is None for x in rows)
        and all(len({x.get(k) for x in rows})==1 for k in ('frame_sha256','roles_sha256','sources_sha256','schemas_sha256')),
        'MODULE_ALL_RANK_BINDING_REFUSED:'+str(rows))
    for cid,row in records.items():store.record(cid,row)
    for role,sites in m.role_sites.items():
        store.record_role(role,sites=sites,proof_sha256=[m.last_report['sha256'],fingerprint(result)])
    for name,recipe in c01_recipes().items():
        if all(role in m.role_sites for role in recipe['roles']):
            # Actual complete joins reach declared numeric operators directly;
            # no opaque GDN edge is inferred merely from the model family.
            store.select_branch(name,'observed_consumer_only',[],[fingerprint(result)])
    m.bound_refs=list(m.refs);m.bound_sources=copy.deepcopy(m.sources)
    return dict(rank=runtime.rank,bound_contracts=6,bindings={c:store.bindings[c] for c in ('C01','C02')},
        roles=store.roles,observed_schemas=result['observed_schemas'],qualification_granted=False)


def check_bound(runtime):
    store=runtime.contract_store
    if any(store.bindings[c]['status']=='PASS' for c in ('C01','C02')):
        try:
            runtime.module_contracts.check_current()
        except Exception as error:
            for cid in ('C01','C02'):
                store.observe_failure(cid,str(error) or type(error).__name__)
            for role in runtime.module_contracts.role_sites:
                store.roles.pop(role,None)
            raise
