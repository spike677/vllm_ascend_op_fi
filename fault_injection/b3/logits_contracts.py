"""C08/C09 live contracts; observers never replace a numeric result."""
import contextlib
import copy
import hashlib
import inspect
import pathlib
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .module_contracts import ModuleContracts,function_identity
from .logits_contract_observer import LogitsObserver
from .logits_contract_join import review_pages
from .vocabulary_contract import describe,review as review_vocabulary
from .contract_observer import request_rows


def definitions():return {n:r for n,r in REGISTRY['recipes'].items() if set(r['required_contract_ids'])&{'C08','C09'}}


def actual_group(runtime):
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    group=get_tp_group()
    require(tuple(group.ranks)==runtime.group.members and group.rank_in_group==runtime.group.local_rank and
            dist.get_world_size(group.cpu_group)==len(runtime.group.members),'LOGITS_ACTUAL_GROUP_CHANGED')
    require(type(group.unique_name) is str and bool(group.unique_name),'LOGITS_ACTUAL_GROUP_NAME')
    return group,dict(members=list(group.ranks),unique_name=group.unique_name)


class LogitsContracts(ModuleContracts):
    def __init__(self,runtime):
        super().__init__(runtime);self.bound_vocabulary=None;self.bound_group=None;self.head=None

    def begin(self,phase):
        r=self.runtime
        require(phase in ('baseline','fault','restored'),'LOGITS_CAPTURE_PHASE')
        require(not r.in_step and all(getattr(r,n).observer is None for n in
            ('module_contracts','quant_contracts','parameter_contracts','logits_contracts')),'LOGITS_CAPTURE_BUSY')
        require((r.owner is not None)==(phase=='fault'),'LOGITS_CAPTURE_OWNER_PHASE');current(r)
        require(not r.audit()['recovery_required'],'LOGITS_RECOVERY_REQUIRED')
        self.phase=phase;self.recipe_name=r.recipe['name'] if phase=='fault' else None
        require(phase!='fault' or self.recipe_name in definitions(),'LOGITS_FAULT_SCOPE')
        head=r.target_cache.get('b3.row19.accumulation_precision',[])
        require(len(head)==1,'LOGITS_SINGLE_LM_HEAD_REQUIRED');site,self.head=head[0]
        self.role_sites={'decoder.lm_head':[site],'decoder.logits':[]}
        for name,definition in definitions().items():
            if 'decoder.logits' in definition['roles']:
                sites=[s for s,_ in r.target_cache.get(name,[])];require(sites,'LOGITS_RUNTIME_TARGET_REQUIRED')
                require(not self.role_sites['decoder.logits'] or self.role_sites['decoder.logits']==sites,'LOGITS_ROLE_TARGETS_DIVERGED')
                self.role_sites['decoder.logits']=sites
        self.active_sites=sorted(r.indices) if phase=='fault' else []
        self.vocabulary=describe(self.head,rank=r.rank,members=r.group.members)
        group,self.group=actual_group(r)
        self.refs,sources=function_identity(self.head)
        for obj,name in ((self.head.quant_method,'apply'),(r.model,'compute_logits'),(r.runner,'execute_model'),
                         (r.runner,'sample_tokens'),(r.runner,'_sample'),(r.runner.sampler,'forward'),(group,'all_gather')):
            fn=getattr(obj,name);target=getattr(fn,'__func__',fn);declared=inspect.getattr_static(type(obj),name,None)
            require(inspect.isfunction(target) and inspect.isfunction(declared),'LOGITS_CALLABLE_SOURCE_REQUIRED:'+name)
            self.refs.extend(((obj,name,target,getattr(fn,'__self__',None)),(type(obj),name,declared,None)))
            for f in (target,declared):
                path=inspect.getsourcefile(f);require(path,'LOGITS_INSTALLED_SOURCE_REQUIRED')
                sources.append(dict(source_path=path,source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
        self.sources={site:sources}
        self.observer=LogitsObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        try:self.observer.install_boundaries(site,self.head,r.permanent_bindings,pin_logits=False)
        except BaseException:self.observer.remove();self.observer=None;raise
        return dict(rank=r.rank,phase=phase,roles=self.role_sites,capture_id=self.observer.capture_id)

    def scope(self,scheduler):
        return contextlib.nullcontext() if self.observer is None else self.observer.scope('execute_model',(scheduler,),{})

    def sample_scope(self,args,kwargs):
        return contextlib.nullcontext() if self.observer is None else self.observer.scope('sample_tokens',args,kwargs)

    def capture_logits(self,result):
        o=self.observer
        if o is None:return
        try:
            require(getattr(o.local,'depth',0)>0,'LOGITS_RESULT_OUTSIDE_EXECUTE')
            o.append(dict(kind='logits_boundary_result',frame=o.local.frame,outputs=o.values(result),
                rows=request_rows(self.runtime.runner),scheduled=getattr(o.local,'scheduled',None)))
        except Exception as error:o.capture_error('LOGITS_RESULT:'+str(error))

    def stop(self):
        report=super().stop();r=self.runtime
        report.update(schema='dcat.logits-contract-observation.v1',group=self.group,vocabulary=self.vocabulary,
            kind=r.recipe['kind'] if self.phase=='fault' else None,
            counts=None if self.phase!='fault' else {s:r.counts[i].detach().cpu().tolist() for s,i in r.indices.items()})
        report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'});return report

    def check_current(self,*,bound=True):
        super().check_current(bound=bound)
        expected_vocab=self.bound_vocabulary if bound else self.vocabulary
        expected_group=self.bound_group if bound else self.group
        require(describe(self.head,rank=self.runtime.rank,members=self.runtime.group.members)==expected_vocab,'LOGITS_VOCABULARY_CHANGED')
        require(actual_group(self.runtime)[1]==expected_group,'LOGITS_GATHER_GROUP_CHANGED')


def review(report):
    require(report.get('sha256')==fingerprint({k:v for k,v in report.items() if k!='sha256'}),'LOGITS_REPORT_SHA')
    require(report['complete'] and not report['errors'],'LOGITS_CAPTURE_INCOMPLETE')
    proof=review_pages(report['pages'],report['group'],report['vocabulary'],kind=report['kind'])
    if report['phase']=='fault':
        definition=definitions().get(report['recipe_name']);require(definition is not None,'LOGITS_FAULT_RECIPE')
        require(set(report['active_sites'])=={s for role in definition['roles'] for s in report['roles'][role]},'LOGITS_FAULT_TARGETS')
        require(report['counts'] and all(c[0]==c[1]>0 and c[2]==0 for c in report['counts'].values()),'LOGITS_FAULT_CONSUMPTION_COUNTS')
    return proof


def bind(runtime):
    p=runtime.logits_contracts;store=runtime.contract_store;reason=None;result=None;records={}
    try:
        require(runtime.owner is None and not runtime.in_step,'LOGITS_BINDING_REQUIRES_IDLE');current(runtime);p.check_current(bound=False)
        require(store.foundation()['status']=='PASS' and store.bindings['C02']['status']=='PASS','LOGITS_NUMERIC_FOUNDATION_REQUIRED')
        require(p.last_report and p.last_report['phase']=='baseline','LOGITS_BASELINE_REQUIRED')
        result=review(p.last_report);require(result['heads'] and result['samples'],'LOGITS_BOTH_CONTRACTS_REQUIRED')
        audit=runtime.audit();require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'LOGITS_BIND_AUDIT_NONZERO')
    except Exception as error:reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        frames=None if result is None else result['frame_sha256'],roles=fingerprint(p.role_sites),sources=fingerprint(p.sources),
        group=getattr(p,'group',None),vocabulary=getattr(p,'vocabulary',None)))
    require(len(rows)==len(runtime.group.members) and {r['rank'] for r in rows}==set(runtime.group.members) and
        all(r['members']==list(runtime.group.members) and r['reason'] is None for r in rows) and
        all(len({fingerprint(r[k]) for r in rows})==1 for k in ('frames','roles','sources','group')),
        'LOGITS_ALL_RANK_BINDING_REFUSED:'+str(rows))
    vocab=review_vocabulary([r['vocabulary'] for r in rows],list(runtime.group.members),[0])
    require(all(r['vocabulary']['vocab_size']==r['vocabulary']['org_vocab_size'] for r in rows),'LOGITS_ADDED_VOCAB_REORDER_UNREVIEWED')
    evidence=dict(inputs=[result['frame_sha256'],fingerprint(vocab)],outputs=[p.last_report['sha256']],consumer=[fingerprint(result)],
        recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],invalidation=[fingerprint(p.sources),store.identity])
    for cid,role in (('C08','decoder.lm_head'),('C09','decoder.logits')):
        records[cid]=dict(status='PASS',layer=REGISTRY['contracts'][cid]['fixed_layer'],deployment_sha256=store.identity,
            boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],proofs=evidence,source_identity_sha256=fingerprint(p.sources),
            sites=[dict(site_id=s,evidence_sha256=[p.last_report['sha256'],fingerprint(result)]) for s in p.role_sites[role]],
            evidence=dict(observation_sha256=p.last_report['sha256'],actual_sampler_input=True),
            mutation_recovery_tested=False,qualification_granted=False)
    trial=copy.deepcopy(store)
    for cid,row in records.items():trial.record(cid,row)
    for cid,row in records.items():store.record(cid,row)
    for role,sites in p.role_sites.items():store.record_role(role,sites=sites,proof_sha256=[p.last_report['sha256'],fingerprint(result)])
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources)
    p.bound_vocabulary=copy.deepcopy(p.vocabulary);p.bound_group=copy.deepcopy(p.group)
    return dict(rank=runtime.rank,bindings={c:store.bindings[c] for c in records},qualification_granted=False)


def check_bound(runtime):
    store=runtime.contract_store
    if any(store.bindings[c]['status']=='PASS' for c in ('C08','C09')):
        try:runtime.logits_contracts.check_current()
        except Exception as error:
            for cid in ('C08','C09'):store.observe_failure(cid,str(error) or type(error).__name__)
            for role in runtime.logits_contracts.role_sites:store.roles.pop(role,None)
            raise
