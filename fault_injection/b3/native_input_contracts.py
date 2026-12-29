"""C04/C05/C26/C27/C28 observations of the original Native input path."""
import copy
import hashlib
import inspect
import pathlib
import torch
from .contract_observer import _ABSENT
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .module_contracts import function_identity
from .quant_contracts import QuantContracts,group_identity
from .native_input_observer import NativeInputObserver as QuantObserver,InputCalls
from .native_input_join import review
from .native import configuration
from .native_row26_contracts import LIBRARY_SHA,agree

NAME='b3.row20.input_buffer_swap'
IDS=('C04','C05','C26','C27','C28')

def definitions():return {NAME:REGISTRY['recipes'][NAME]}

class NativeInputContracts(QuantContracts):
    def begin(self, phase):
        r = self.runtime
        self.config=configuration()
        require(self.config==r.native_config and self.config['sha256']==LIBRARY_SHA,'NATIVE20_LIBRARY')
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
        self.install_native_observations(o,schemes,modules,phase)
        return dict(rank=r.rank, phase=phase, sites=len(modules), roles=roles, capture_id=o.capture_id)

    def install_native_observations(self,o,schemes,modules,phase):
        from . import native,quant
        from fault_injection.engines.native_regions import NativeRegions
        try:
            calls=InputCalls(o,self.runtime,[(site,module,fn) for site,module,scheme,fn,sig in schemes.values()],baseline=phase!='fault')
            decoders={name:module for name,module in self.runtime.modules.items()
                if hasattr(module,'input_layernorm') and hasattr(module,'post_attention_layernorm')
                and any(site.startswith(name+'.') for site in modules)}
            require(decoders,'NATIVE20_DECODERS')
            for name,decoder in decoders.items():
                for label in ('input_layernorm','post_attention_layernorm'):
                    obj=getattr(decoder,label);refs,sources=function_identity(obj)
                    self.refs.extend(refs);self.sources[name+'.'+label]=sources
            frozen=[]
            for mod in (native,quant):
                path=inspect.getsourcefile(mod)
                digest=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
                expected='bfe415b1108c9a7666afd6d99ce183028e0d4f13ee15da5f03db141d218e5f81' if mod is native else '4bf75bfef7924077dfa74061d24cbd747ccef2f45f3b28610cd3683e1c674dba'
                require(digest==expected,'NATIVE20_FROZEN_IMPLEMENTATION')
                frozen.append(dict(source_path=path,source_sha256=digest))
            for label in ('acquire','copy','consumed','restore'):
                fn=getattr(NativeRegions,label);self.refs.append((NativeRegions,label,fn,None))
                path=inspect.getsourcefile(fn);frozen.append(dict(source_path=path,source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
            frozen.append(dict(source_path=self.config['path'],source_sha256=LIBRARY_SHA))
            for site in modules:self.sources[site].extend(frozen)
            calls.install_norms(decoders);o.native_calls=calls
            self.runtime.quant_contracts.observer=o
        except BaseException:
            o.remove();self.observer=None;raise

    def stop(self):
        require(self.runtime.quant_contracts.observer is self.observer,'NATIVE20_OBSERVER_OWNER')
        report=super().stop();self.runtime.quant_contracts.observer=None
        self.check_current(bound=False)
        report.update(schema='dcat.native-input-contract.v1',native_library=self.config)
        report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'})
        return report

    def check_current(self,*,bound=True):
        super().check_current(bound=bound)
        require(configuration()==self.config==self.runtime.native_config,'NATIVE20_STARTUP_CHANGED')


def bind(runtime):
    p=runtime.native_input_contracts;store=runtime.contract_store;reason=None;proof=None;records={}
    try:
        require(runtime.owner is None and not runtime.in_step and p.observer is None,'NATIVE20_BIND_IDLE')
        current(runtime);p.check_current(bound=False)
        require(store.foundation()['status']=='PASS' and p.last_report['phase']=='baseline','NATIVE20_BASELINE')
        require(group_identity(runtime)==p.last_report['tp_group'],'NATIVE20_LIVE_GROUP')
        proof=review(p.last_report);audit=runtime.audit()
        require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'NATIVE20_AUDIT_NONZERO')
        evidence=dict(inputs=[proof['frames_sha256']],outputs=[p.last_report['sha256']],
            consumer=[proof['sha256'],proof['quant_sha256']],recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],
            invalidation=[fingerprint(p.sources)])
        sites=p.role_sites['decoder.native_residual_projection'];trial=copy.deepcopy(store)
        for cid in IDS:
            record=dict(status='PASS',layer=REGISTRY['contracts'][cid]['fixed_layer'],deployment_sha256=store.identity,
                boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],source_identity_sha256=fingerprint(p.sources),
                proofs=evidence,sites=[dict(site_id=s,evidence_sha256=[proof['sha256']]) for s in sites],
                qualification_granted=False,mutation_recovery_tested=False)
            trial.record(cid,record);records[cid]=record
        trial.select_branch(NAME,'prepared_branch_only',[],[proof['quant_sha256']])
    except Exception as error:reason=str(error) or type(error).__name__
    agree(runtime,dict(reason=reason,frames=None if proof is None else proof['frames_sha256'],sources=fingerprint(p.sources)))
    for cid,record in records.items():store.record(cid,record)
    store.record_role('decoder.native_residual_projection',sites=p.role_sites['decoder.native_residual_projection'],proof_sha256=[proof['sha256']])
    store.select_branch(NAME,'prepared_branch_only',[],[proof['quant_sha256']])
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources)
    # C04/C05 retain their existing shared invalidation hook. Add the actual
    # observed objects to its registry; do not install a second permissive gate.
    q=runtime.quant_contracts
    q.bound_refs.extend(p.refs);q.bound_sources.update(copy.deepcopy(p.sources))
    q.bound_group=copy.deepcopy(p.group);q.role_sites.update(copy.deepcopy(p.role_sites))
    return dict(rank=runtime.rank,bindings={cid:store.bindings[cid] for cid in IDS},qualification_granted=False)


def check_bound(runtime):
    store=runtime.contract_store
    if store.bindings['C28']['status']=='PASS':
        try:runtime.native_input_contracts.check_current()
        except Exception as error:
            for cid in IDS:store.observe_failure(cid,str(error))
            raise
