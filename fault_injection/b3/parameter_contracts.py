"""Live C32--C35 entry contracts, separate from unchanged weight mathematics."""
import copy
import hashlib
import inspect
import pathlib
from .entry_contract_catalog import REGISTRY
from .recipes import RECIPES
from .environment import fingerprint
from .foundation_binding import current,require,ZERO,mac
from .module_contracts import ModuleContracts,function_identity
from .parameter_observer import ParameterObserver,review_parameter_pages
from .parameter_storage_probe import private_roundtrip,layout
from .storage import SlotLedger
from .vocabulary_contract import describe,review as review_vocabulary


def definitions():return {name:row for name,row in REGISTRY['recipes'].items() if RECIPES[name]['kind']=='weight'}


class ParameterContracts(ModuleContracts):
    def __init__(self,runtime):
        super().__init__(runtime)
        self.parameter_refs=[];self.bound_parameter_refs=[];self.probe_report=None;self.probe_nonces=set();self.bound_vocabulary=None

    def begin(self,phase):
        r=self.runtime
        require(getattr(getattr(r,'logits_contracts',None),'observer',None) is None,'PARAMETER_LOGITS_OBSERVER_ACTIVE')
        require(phase in ('baseline','fault','restored'),'PARAMETER_CAPTURE_PHASE')
        require(self.observer is None and not r.in_step and r.module_contracts.observer is None and
                r.quant_contracts.observer is None,'PARAMETER_CAPTURE_BUSY')
        require((r.owner is not None)==(phase=='fault'),'PARAMETER_CAPTURE_OWNER_PHASE')
        current(r);require(not r.audit()['recovery_required'],'PARAMETER_RECOVERY_REQUIRED')
        self.recipe_name=r.recipe['name'] if phase=='fault' else None
        chosen=definitions()
        if phase=='fault':
            require(self.recipe_name in chosen,'PARAMETER_RECIPE_OUTSIDE_SCOPE');chosen={self.recipe_name:chosen[self.recipe_name]}
        self.roles={};modules={};fields={}
        for name,definition in chosen.items():
            pairs=r.target_cache.get(name,[])
            require(pairs,'PARAMETER_RUNTIME_TARGETS_MISSING:'+name)
            for role in definition['roles']:
                sites=[site for site,_ in pairs]
                require(role not in self.roles or self.roles[role]==sites,'PARAMETER_ROLE_TARGETS_DIVERGED')
                self.roles[role]=sites;modules.update(pairs)
                for site,_ in pairs:fields.setdefault(site,set()).add('weight_scale' if RECIPES[name]['handler']=='weight_scale' else 'weight')
        self.role_sites=self.roles;self.phase=phase;self.active_sites=sorted(r.indices) if phase=='fault' else []
        require(phase!='fault' or set(modules)==set(self.active_sites),'PARAMETER_ACTIVE_TARGETS_DIVERGED')
        self.refs=[];self.sources={};self.parameter_refs=[];schemes=set()
        o=ParameterObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        self.observer=o
        try:
            for site,module in modules.items():
                refs,sources=function_identity(module)
                scheme=module.quant_method
                if hasattr(scheme,'quant_method'):scheme=scheme.quant_method
                require(id(scheme) not in schemes,'PARAMETER_SHARED_SCHEME_REFUSED');schemes.add(id(scheme))
                original=scheme.apply;target=getattr(original,'__func__',original)
                refs.append((scheme,'apply',target,getattr(original,'__self__',None)))
                declared=inspect.getattr_static(type(scheme),'apply',None)
                refs.append((type(scheme),'apply',declared,None))
                for fn in (target,declared):
                    path=inspect.getsourcefile(fn);require(path,'PARAMETER_APPLY_SOURCE_REQUIRED')
                    sources.append(dict(source_path=path,source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
                identity_fields=set(fields[site])
                if 'weight_scale' in identity_fields:identity_fields.add('weight_scale_fp32')
                for field in identity_fields:
                    tensor=getattr(module,field)
                    self.parameter_refs.append((module,field,tensor,SlotLedger.identity(tensor),layout(tensor)))
                self.refs.extend(refs);self.sources[site]=sources
                o.observe_apply(site,module,scheme,sorted(fields[site]),r.permanent_bindings)
            o.installed=True
        except BaseException:
            o.remove();self.observer=None;raise
        self.required=sorted(site+':'+field for site,values in fields.items() for field in values)
        return dict(rank=r.rank,phase=phase,parameters=self.required,roles=self.role_sites,capture_id=o.capture_id)

    def stop(self):
        report=super().stop();r=self.runtime
        report['schema']='dcat.parameter-contract-observation.v1';report['required_parameters']=self.required
        report['counts']=None if self.phase!='fault' else {site:r.counts[index].detach().cpu().tolist() for site,index in r.indices.items()}
        report['vocabulary_guards']=dict(r.vocabulary_guards) if self.phase=='fault' else {}
        report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'})
        return report

    def check_parameters(self,*,bound=True):
        for module,field,tensor,identity,original_layout in (self.bound_parameter_refs if bound else self.parameter_refs):
            require(getattr(module,field,None) is tensor and SlotLedger.identity(tensor)==identity and
                    layout(tensor)==original_layout,'PARAMETER_LIVE_STORAGE_CHANGED')
        if bound and self.bound_vocabulary is not None:
            r=self.runtime;head=r.target_cache['b3.row12.vocabulary_collapse'][0][1]
            require(describe(head,rank=r.rank,members=r.group.members)==self.bound_vocabulary,'PARAMETER_VOCABULARY_CHANGED')

    def snapshot_state(self):
        r=self.runtime
        require(r.owner is not None and r.recipe['name'] in definitions() and not r.in_step,'PARAMETER_SNAPSHOT_ACTIVE_IDLE_REQUIRED')
        r.fence();self.check_parameters()
        return dict(rank=r.rank,owner=r.owner,generation=r.generation,recipe_name=r.recipe['name'],
            snapshots=[dict(snapshot_class=type(s).__name__,bytes=s.size,before_sha256=s.before_sha256,
                fault_sha256=s.digest(),layout=layout(s.tensor)) for s in r.snapshots],
            vocabulary_guards=dict(r.vocabulary_guards),qualification_granted=False)

    def probe(self,payload):
        """Called only by the authenticated host while its scheduler is paused."""
        r=self.runtime;reason=None;head=None;proof=None;prepared=[]
        try:
            require(isinstance(payload,dict) and set(payload)=={'statement','mac'},'PARAMETER_PROBE_HOST_STATEMENT_REQUIRED')
            statement=payload['statement']
            require(mac(statement)==payload['mac'] and statement.get('schema')=='dcat.parameter-private-probe.v1' and
                statement.get('members')==list(r.group.members) and statement.get('ingress_drained') is True and
                statement.get('own_scheduler_paused') is True and statement.get('nonce') not in self.probe_nonces,
                'PARAMETER_PROBE_TRUSTED_PAUSE_REQUIRED')
            require(statement.get('workers',{}).get(str(r.rank))==r.boot_id,'PARAMETER_PROBE_BOOT_CHANGED')
            require(r.owner is None and not r.in_step and self.observer is None,'PARAMETER_PROBE_IDLE_REQUIRED')
            current(r);self.check_current(bound=False);self.check_parameters(bound=False)
            require(r.contract_store.foundation()['status']=='PASS','PARAMETER_FOUNDATION_REQUIRED')
            require(self.last_report and self.last_report['phase']=='baseline','PARAMETER_BASELINE_REQUIRED')
            proof=review(self.last_report)
            audit=r.audit();require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'PARAMETER_PROBE_AUDIT_NONZERO')
            pairs=r.target_cache['b3.row12.vocabulary_collapse'];require(len(pairs)==1,'PARAMETER_SINGLE_HEAD_REQUIRED')
            head=describe(pairs[0][1],rank=r.rank,members=r.group.members)
        except Exception as error:reason=str(error) or type(error).__name__
        peers=r.exchange(dict(rank=r.rank,members=list(r.group.members),reason=reason,vocabulary=head))
        require(len(peers)==len(r.group.members) and {p['rank'] for p in peers}==set(r.group.members) and
            all(p['members']==list(r.group.members) and p['reason'] is None for p in peers),'PARAMETER_PROBE_ALL_RANK_REFUSED:'+str(peers))
        ownership=review_vocabulary([p['vocabulary'] for p in peers],r.group.members,RECIPES['b3.row12.vocabulary_collapse']['token_ids'])
        reason=None
        try:
            r.fence()
            seen=set()
            for name,definition in definitions().items():
                handler=RECIPES[name]['handler']
                for site,module in r.target_cache[name]:
                    if handler=='vocabulary_zero':
                        local=ownership['by_rank'][str(r.rank)]['local_rows']
                        from .weights import vocabulary_rows
                        require(vocabulary_rows(module,r.modules,RECIPES[name]['token_ids'])==local,'PARAMETER_VOCAB_HANDLER_MAPPING_CHANGED')
                        if not local:
                            prepared.append(dict(site=site,parameter='weight',zero_write_proven=True,local_rows=[]));continue
                        targets=[('weight',module.weight[local[0]:local[-1]+1],True)]
                    elif handler=='weight_scale':
                        import torch
                        require(module.weight_scale.dtype==torch.bfloat16 and module.weight_scale_fp32.dtype==torch.float32 and
                            torch.equal(module.weight_scale.float(),module.weight_scale_fp32),'PARAMETER_DERIVED_SCALE_CHANGED')
                        targets=[('weight_scale',module.weight_scale,True),('weight_scale_fp32',module.weight_scale_fp32,True)]
                    else:
                        import torch
                        require(module.weight.dtype==torch.int8,'PARAMETER_REAL_INT8_REQUIRED')
                        targets=[('weight',module.weight,False)]
                    for field,tensor,dense in targets:
                        key=(site,field)
                        if key in seen:continue
                        seen.add(key)
                        item=private_roundtrip(tensor,dense=dense,budget=RECIPES[name]['snapshot_cap_bytes'])
                        prepared.append(dict(site=site,parameter=field,probe=item))
            self.check_parameters(bound=False);r.fence()
        except Exception as error:reason=str(error) or type(error).__name__
        peers=r.exchange(dict(rank=r.rank,members=list(r.group.members),reason=reason,parameters=len(prepared)))
        require(len(peers)==len(r.group.members) and {p['rank'] for p in peers}==set(r.group.members) and
            all(p['reason'] is None for p in peers),'PARAMETER_PRIVATE_PROBE_FAILED:'+str(peers))
        self.probe_nonces.add(statement['nonce'])
        self.probe_report=dict(rank=r.rank,members=list(r.group.members),boot_id=r.boot_id,nonce=statement['nonce'],
            observation_sha256=self.last_report['sha256'],parameters=prepared,vocabulary=ownership,local_vocabulary=head,
            host_statement_sha256=fingerprint(statement),live_parameter_mutation_recovery_tested=False,qualification_granted=False)
        self.probe_report['sha256']=fingerprint(self.probe_report)
        return self.probe_report


def review(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'}),'PARAMETER_REPORT_SHA')
    require(report['complete'] and not report['errors'],'PARAMETER_CAPTURE_INCOMPLETE')
    proof=review_parameter_pages(report['pages'],set(report['required_parameters']))
    if report['phase']=='fault':
        require(report['recipe_name'] in definitions(),'PARAMETER_FAULT_RECIPE_SCOPE')
        require(set(report['counts'])==set(report['active_sites']),'PARAMETER_FAULT_TARGET_SET')
        for site,count in report['counts'].items():
            zero=report['vocabulary_guards'].get(site)=='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'
            require(len(count)==3 and count[1]>0 and count[2]==0 and (count[0]==0 if zero else count[0]>0),
                    'PARAMETER_ACTUAL_CONSUMPTION_OR_WRITE_MISSING')
    return proof


def bind(runtime):
    p=runtime.parameter_contracts;store=runtime.contract_store;reason=None;records={};result=None
    try:
        require(runtime.owner is None and not runtime.in_step and p.observer is None,'PARAMETER_BIND_IDLE_REQUIRED')
        current(runtime);p.check_current(bound=False);p.check_parameters(bound=False)
        require(store.foundation()['status']=='PASS' and store.bindings['C02']['status']=='PASS','PARAMETER_NUMERIC_FOUNDATION_REQUIRED')
        result=review(p.last_report)
        probe=p.probe_report
        require(probe and probe['observation_sha256']==p.last_report['sha256'] and probe['boot_id']==runtime.boot_id,
                'PARAMETER_PRIVATE_RECOVERY_PROBE_REQUIRED')
        audit=runtime.audit();require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'PARAMETER_BIND_AUDIT_NONZERO')
        evidence=dict(inputs=[result['frame_sha256']],outputs=[p.last_report['sha256']],consumer=[fingerprint(result)],
            recovery_boundary=[probe['sha256'],fingerprint(audit)],invalidation=[fingerprint(p.sources),store.identity])
        for cid in ('C32','C33','C34','C35'):
            sites=(p.role_sites['attention.output_projection'] if cid in ('C32','C34') else
                   p.role_sites['attention.output_projection']+p.role_sites['decoder.lm_head'])
            records[cid]=dict(status='PASS',layer=REGISTRY['contracts'][cid]['fixed_layer'],deployment_sha256=store.identity,
                boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],proofs=evidence,source_identity_sha256=fingerprint(p.sources),
                sites=[dict(site_id=site,evidence_sha256=[p.last_report['sha256'],probe['sha256']]) for site in sites],
                evidence=dict(parameter_reads=True,private_layout_recovery_probe=True,vocabulary=fingerprint(probe['vocabulary'])),
                mutation_recovery_tested=False,qualification_granted=False)
        trial=copy.deepcopy(store)
        for cid,row in records.items():trial.record(cid,row)
    except Exception as error:reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        frames=None if result is None else result['frame_sha256'],roles=fingerprint(p.role_sites),sources=fingerprint(p.sources)))
    require(len(rows)==len(runtime.group.members) and {r['rank'] for r in rows}==set(runtime.group.members) and
        all(r['members']==list(runtime.group.members) and r['reason'] is None for r in rows) and
        all(len({r[k] for r in rows})==1 for k in ('frames','roles','sources')),'PARAMETER_ALL_RANK_BIND_REFUSED:'+str(rows))
    for cid,row in records.items():store.record(cid,row)
    for role,sites in p.role_sites.items():store.record_role(role,sites=sites,proof_sha256=[p.last_report['sha256'],p.probe_report['sha256']])
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources);p.bound_parameter_refs=list(p.parameter_refs)
    p.bound_vocabulary=copy.deepcopy(p.probe_report['local_vocabulary'])
    return dict(rank=runtime.rank,bindings={c:store.bindings[c] for c in records},qualification_granted=False,
                mutation_recovery_tested=False)


def check_bound(runtime):
    store=runtime.contract_store
    if any(store.bindings[c]['status']=='PASS' for c in ('C32','C33','C34','C35')):
        try:runtime.parameter_contracts.check_current();runtime.parameter_contracts.check_parameters()
        except Exception as error:
            for cid in ('C32','C33','C34','C35'):store.observe_failure(cid,str(error) or type(error).__name__)
            for role in runtime.parameter_contracts.role_sites:store.roles.pop(role,None)
            raise
