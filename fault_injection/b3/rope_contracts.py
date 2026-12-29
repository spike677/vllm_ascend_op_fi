"""Live C13 bindings; MLA and pre-RoPE reference contracts remain separate."""
import copy
import inspect
import hashlib
import pathlib
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .module_contracts import ModuleContracts,function_identity
from .rope_contract_observer import RopeObserver,install_parents
from .rope_contract_join import review_pages
from .rope import multimodal_branch
from .stack import source_matches


def definitions():return {n:r for n,r in REGISTRY['recipes'].items() if 'attention.rope' in r['roles']}


def validate_parent(runtime,module):
    """Resolve only our recorded dispatcher to its original bound method."""
    fn=module.forward;declared=inspect.getattr_static(type(module),'forward')
    original=fn
    if not (inspect.ismethod(fn) and fn.__self__ is module and fn.__func__ is declared):
        require(any(obj is module and name=='forward' and wrapper is fn
            for obj,name,wrapper in getattr(runtime,'permanent_bindings',[])),'ROPE_FOREIGN_FORWARD')
        defaults=getattr(fn,'__kwdefaults__',{}) or {}
        original=defaults.get('_original')
        require(defaults.get('_module') is module and inspect.ismethod(original)
            and original.__self__ is module and original.__func__ is declared,'ROPE_OWNED_ORIGINAL_UNPROVEN')
    if runtime.model_device.type!='cpu':
        require(source_matches(runtime,'rope.attention',inspect.getsourcefile(original)),'B3_FUSED_ROPE_SOURCE_CHANGED')
    cache=module.rotary_emb.cos_sin_cache
    require(cache.ndim==2 and cache.shape[0]>=2 and cache.shape[-1]%2==0,'B3_ROPE_CACHE_LAYOUT')
    return original


def geometry(module):
    rot=module.rotary_emb;cache=rot.cos_sin_cache
    return dict(num_q_heads=module.num_heads,num_kv_heads=module.num_kv_heads,head_size=module.head_dim,
        eps=module.config.rms_norm_eps,model_type=module.config.model_type,mrope_section=list(rot.mrope_section),
        is_interleaved=rot.mrope_interleaved,rope_dim=rot.rotary_dim,has_gate=module.attn_output_gate,
        cache_shape=list(cache.shape),cache_stride=list(cache.stride()),cache_dtype=str(cache.dtype),
        cache_device=str(cache.device),cache_version=cache._version)


class RopeContracts(ModuleContracts):
    def begin(self,phase):
        r=self.runtime;current(r)
        require(phase in ('baseline','fault','restored'),'ROPE_PHASE')
        require(not r.in_step and all(getattr(r,n).observer is None for n in
            ('module_contracts','quant_contracts','parameter_contracts','logits_contracts','vision_contracts','rope_contracts')),'ROPE_CAPTURE_BUSY')
        require((r.owner is not None)==(phase=='fault'),'ROPE_OWNER_PHASE')
        require(not r.audit()['recovery_required'],'ROPE_RECOVERY_REQUIRED')
        self.phase=phase;self.recipe_name=r.recipe['name'] if phase=='fault' else None
        require(phase!='fault' or self.recipe_name in definitions(),'ROPE_RECIPE_REQUIRED')
        self.handler=r.recipe['handler'] if phase=='fault' else None
        parents={}
        for name in definitions():
            for site,_ in r.target_cache.get(name,[]):
                parent=site.rsplit('.',1)[0];parents[site]=r.modules[parent]
        require(parents,'ROPE_TARGETS_REQUIRED');self.active_sites=sorted(r.indices) if phase=='fault' else []
        require(phase!='fault' or self.active_sites==sorted(parents),'ROPE_ACTIVE_TARGETS')
        self.role_sites={'attention.rope':sorted(parents)};self.refs=[];self.sources={};self.layouts={};self.cache_refs={}
        for site,module in parents.items():
            require(multimodal_branch(module),'ROPE_MLA_OR_OTHER_BRANCH_UNOBSERVED');validate_parent(r,module)
            parent=site.rsplit('.',1)[0];refs,sources=function_identity(module)
            declared=inspect.getattr_static(type(module),'forward');refs.append((type(module),'forward',declared,None))
            path=inspect.getsourcefile(declared);require(path,'ROPE_SOURCE_REQUIRED')
            sources.append(dict(source_path=path,source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
            self.refs.extend(refs);self.sources[parent]=sources
            self.layouts[site]=geometry(module);self.cache_refs[site]=module.rotary_emb.cos_sin_cache
        self.observer=RopeObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        try:install_parents(self.observer,parents,self.handler)
        except BaseException:self.observer.remove();self.observer=None;raise
        return dict(rank=r.rank,roles=self.role_sites,phase=phase,capture_id=self.observer.capture_id)

    def stop(self):
        report=super().stop();r=self.runtime
        report.update(schema='dcat.rope-contract-observation.v1',handler=self.handler,layouts=self.layouts,
            counts=None if self.phase!='fault' else {s:r.counts[i].detach().cpu().tolist() for s,i in r.indices.items()})
        report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'});return report

    def check_current(self,*,bound=True):
        super().check_current(bound=bound)
        layouts=self.bound_layouts if bound else self.layouts
        refs=self.bound_cache_refs if bound else self.cache_refs
        for site,layout in layouts.items():
            module=self.runtime.modules[site.rsplit('.',1)[0]]
            require(module.rotary_emb.cos_sin_cache is refs[site] and geometry(module)==layout,'ROPE_CACHE_OR_GEOMETRY_CHANGED')


def review(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'}),'ROPE_REPORT_SHA')
    require(report['complete'] and not report['errors'],'ROPE_CAPTURE_INCOMPLETE')
    sites=report['roles']['attention.rope'];proof=review_pages(report['pages'],sites,handler=report['handler'])
    if report['phase']=='fault':
        require(report['recipe_name'] in definitions() and set(report['active_sites'])==set(sites),'ROPE_FAULT_SCOPE')
        require(report['counts'] and all(c[0]==c[1]>0 and c[2]==0 for c in report['counts'].values()),'ROPE_CONSUMPTION_COUNTS')
    return proof


def bind(runtime):
    p=runtime.rope_contracts;store=runtime.contract_store;reason=None;record=None;proof=None
    try:
        require(runtime.owner is None and not runtime.in_step,'ROPE_BIND_IDLE');current(runtime);p.check_current(bound=False)
        require(store.foundation()['status']=='PASS','ROPE_FOUNDATION_REQUIRED')
        require(p.last_report and p.last_report['phase']=='baseline','ROPE_BASELINE_REQUIRED');proof=review(p.last_report)
        audit=runtime.audit();require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'ROPE_AUDIT_NONZERO')
        evidence=dict(inputs=[fingerprint(p.role_sites),fingerprint(p.layouts)],outputs=[p.last_report['sha256']],consumer=[proof['sha256']],
            recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],invalidation=[fingerprint(p.sources)])
        record=dict(status='PASS',layer=REGISTRY['contracts']['C13']['fixed_layer'],deployment_sha256=store.identity,
            boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],source_identity_sha256=fingerprint(p.sources),
            proofs=evidence,sites=[dict(site_id=s,evidence_sha256=[proof['sha256']]) for s in p.role_sites['attention.rope']],
            qualification_granted=False,mutation_recovery_tested=False)
        trial=copy.deepcopy(store);trial.record('C13',record)
    except Exception as error:reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        roles=fingerprint(p.role_sites),sources=fingerprint(p.sources),
        frames=None if proof is None else fingerprint([dict(frame=c['frame'],rows=c['rows'],options=c['fused']['actual_options']) for c in proof['calls']])))
    require(len(rows)==len(runtime.group.members) and {r['rank'] for r in rows}==set(runtime.group.members)
        and all(r['reason'] is None and r['members']==list(runtime.group.members) for r in rows)
        and all(len({r[k] for r in rows})==1 for k in ('roles','sources','frames')),'ROPE_ALL_RANK_BINDING_REFUSED:'+str(rows))
    store.record('C13',record);store.record_role('attention.rope',sites=p.role_sites['attention.rope'],proof_sha256=[proof['sha256']])
    for name in definitions():store.select_branch(name,'model_family_approved_branch',['C13'],[proof['sha256']])
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources);p.bound_layouts=copy.deepcopy(p.layouts);p.bound_cache_refs=dict(p.cache_refs)
    return dict(rank=runtime.rank,binding=store.bindings['C13'],qualification_granted=False)


def check_bound(runtime):
    store=runtime.contract_store
    if store.bindings['C13']['status']=='PASS':
        try:runtime.rope_contracts.check_current()
        except Exception as error:store.observe_failure('C13',str(error));store.roles.pop('attention.rope',None);raise
