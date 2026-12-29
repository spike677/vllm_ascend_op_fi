"""Live C10 and visual C01/C02 evidence, separate from fault mathematics."""
import copy
import inspect
import hashlib
import pathlib
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .module_contracts import ModuleContracts,function_identity
from .vision_contract_observer import VisionObserver
from .vision_contract_join import review_pages
from .vision import validate

def definitions():
    return {n:r for n,r in REGISTRY['recipes'].items() if 'vision.patch_conv3d' in r['roles']}

class VisionContracts(ModuleContracts):
    def begin(self,phase):
        r=self.runtime
        require(phase in ('baseline','fault','restored'),'VISION_PHASE')
        require(not r.in_step and all(getattr(r,n).observer is None for n in
            ('module_contracts','quant_contracts','parameter_contracts','logits_contracts','vision_contracts')),'VISION_CAPTURE_BUSY')
        require((r.owner is not None)==(phase=='fault'),'VISION_OWNER_PHASE');current(r)
        require(not r.audit()['recovery_required'],'VISION_RECOVERY_REQUIRED')
        chosen=definitions();self.phase=phase;self.recipe_name=r.recipe['name'] if phase=='fault' else None
        require(phase!='fault' or self.recipe_name in chosen,'VISION_RECIPE_REQUIRED')
        self.handler=r.recipe.get('handler') if phase=='fault' else None
        if phase=='fault' and r.recipe['kind']=='transient':self.handler='output_gain'
        modules={}
        for name in chosen:modules.update(r.target_cache.get(name,[]))
        require(modules,'VISION_ACTUAL_TARGET_REQUIRED')
        self.role_sites={'vision.patch_conv3d':sorted(modules)}
        self.active_sites=sorted(r.indices) if phase=='fault' else []
        require(phase!='fault' or self.active_sites==sorted(modules),'VISION_ACTIVE_TARGETS')
        self.refs=[];self.sources={}
        for site,module in modules.items():
            validate(module)
            refs,sources=function_identity(module)
            for name in ('_forward_conv',):
                fn=getattr(module,name);declared=inspect.getattr_static(type(module),name,None)
                require(inspect.ismethod(fn) and fn.__self__ is module and fn.__func__ is declared,'VISION_REAL_CONV_METHOD')
                refs.extend(((module,name,fn.__func__,module),(type(module),name,declared,None)))
                path=inspect.getsourcefile(declared);require(path,'VISION_SOURCE_REQUIRED')
                sources.append(dict(source_path=path,source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
            self.refs.extend(refs);self.sources[site]=sources
        self.observer=VisionObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        try:self.observer.install_targets(modules)
        except BaseException:self.observer.remove();self.observer=None;raise
        return dict(rank=r.rank,roles=self.role_sites,phase=phase,capture_id=self.observer.capture_id)

    def stop(self):
        report=super().stop();r=self.runtime
        report.update(schema='dcat.vision-contract-observation.v1',handler=self.handler,
            counts=None if self.phase!='fault' else {s:r.counts[i].detach().cpu().tolist() for s,i in r.indices.items()})
        report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'});return report

def review(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'}),'VISION_REPORT_SHA')
    require(report['complete'] and not report['errors'],'VISION_CAPTURE_INCOMPLETE')
    sites=report['roles']['vision.patch_conv3d']
    proof=review_pages(report['pages'],sites,handler=report['handler'])
    if report['phase']=='fault':
        require(report['recipe_name'] in definitions() and set(report['active_sites'])==set(sites),'VISION_FAULT_SCOPE')
        require(report['counts'] and all(c[0]==c[1]>0 and c[2]==0 for c in report['counts'].values()),'VISION_CONSUMPTION_COUNTS')
    return proof

def bind(runtime):
    p=runtime.vision_contracts;store=runtime.contract_store;reason=None;records={};proof=None
    try:
        require(runtime.owner is None and not runtime.in_step,'VISION_BIND_IDLE');current(runtime);p.check_current(bound=False)
        require(store.foundation()['status']=='PASS' and all(store.bindings[c]['status']=='PASS' for c in ('C01','C02')),'VISION_FOUNDATION_REQUIRED')
        require(p.last_report and p.last_report['phase']=='baseline','VISION_BASELINE_REQUIRED');proof=review(p.last_report)
        audit=runtime.audit();require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'VISION_AUDIT_NONZERO')
        evidence=dict(inputs=[fingerprint(p.role_sites)],outputs=[p.last_report['sha256']],consumer=[proof['sha256']],
            recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],invalidation=[fingerprint(p.sources)])
        sites=[dict(site_id=s,evidence_sha256=[proof['sha256']]) for s in p.role_sites['vision.patch_conv3d']]
        records['C10']=dict(status='PASS',layer=REGISTRY['contracts']['C10']['fixed_layer'],deployment_sha256=store.identity,
            boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],source_identity_sha256=fingerprint(p.sources),
            proofs=evidence,sites=sites,qualification_granted=False,mutation_recovery_tested=False)
        for cid in ('C01','C02'):
            row=copy.deepcopy(store.bindings[cid]);row.pop('binding_sha256',None)
            row['sites']=[s for s in row['sites'] if s['site_id'] not in p.role_sites['vision.patch_conv3d']]+sites
            for key in evidence:row['proofs'][key]=sorted(set(row['proofs'][key]+evidence[key]))
            row['visual_observation_sha256']=p.last_report['sha256'];records[cid]=row
        trial=copy.deepcopy(store)
        for cid,row in records.items():trial.record(cid,row)
    except Exception as error:reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        roles=fingerprint(p.role_sites),sources=fingerprint(p.sources),
        frames=None if proof is None else fingerprint([dict(frame=c['frame'],rows=c['input']['rows'],shape=c['input']['inputs']['input'][0]['shape']) for c in proof['calls']])))
    require(len(rows)==len(runtime.group.members) and {r['rank'] for r in rows}==set(runtime.group.members)
        and all(r['reason'] is None and r['members']==list(runtime.group.members) for r in rows)
        and all(len({r[k] for r in rows})==1 for k in ('roles','sources','frames')),'VISION_ALL_RANK_BINDING_REFUSED:'+str(rows))
    for cid,row in records.items():store.record(cid,row)
    store.record_role('vision.patch_conv3d',sites=p.role_sites['vision.patch_conv3d'],proof_sha256=[proof['sha256']])
    for name,definition in definitions().items():
        if 'C01' in definition['required_contract_ids']:store.select_branch(name,'observed_consumer_only',[],[proof['sha256']])
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources)
    return dict(rank=runtime.rank,bindings={c:store.bindings[c] for c in records},qualification_granted=False)

def check_bound(runtime):
    store=runtime.contract_store
    if store.bindings['C10']['status']=='PASS':
        try:runtime.vision_contracts.check_current()
        except Exception as error:
            store.observe_failure('C10',str(error));store.roles.pop('vision.patch_conv3d',None);raise
