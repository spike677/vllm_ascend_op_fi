"""Live C26/C27/C29/C30 adapters for the actual-geometry whole-region path."""
import copy
import hashlib
import inspect
from pathlib import Path
from .attention_contracts import AttentionContracts
from .attention_fia_contract import FIA
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .module_contracts import function_identity,RULES
from .native_row26_observer import Row26Calls
from .native_row26_join import review

NAME='b3.row26.attention_destination'
IDS=('C26','C27','C29','C30')
LIBRARY_SHA='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'
FROZEN={'row26':'d2dcf9a9d86d7716ba6fcf59d81119254932dbc4ecce386ad3227fa580c63fcf',
        'row26_geometry':'3644d34b3c20ae8e0bd097b1e5f3ff6fee275d181b109bd86fff5eb481db5dc3',
        'native':'bfe415b1108c9a7666afd6d99ce183028e0d4f13ee15da5f03db141d218e5f81'}


class NativeRow26Contracts(AttentionContracts):
    target_name=NAME

    def begin(self,phase):
        from . import native,row26,row26_geometry
        from fault_injection.engines.native_regions import NativeRegions
        r=self.runtime
        self.config=native.configuration()
        require(self.config==r.native_config and self.config['sha256']==LIBRARY_SHA,'NATIVE26_LIBRARY_IDENTITY')
        value=super().begin(phase);o=self.observer
        try:
            norms={}
            frozen=[]
            for name,module in (('native',native),('row26',row26),('row26_geometry',row26_geometry)):
                path=inspect.getsourcefile(module)
                require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==FROZEN[name],'NATIVE26_FROZEN_'+name)
                frozen.append(dict(source_path=path,source_sha256=FROZEN[name]))
            frozen.append(dict(source_path=self.config['path'],source_sha256=LIBRARY_SHA))
            for method in ('acquire','copy','consumed','restore'):
                fn=getattr(NativeRegions,method);self.refs.append((NativeRegions,method,fn,None))
                path=inspect.getsourcefile(fn)
                frozen.append(dict(source_path=path,source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()))
            for site in self.layouts:
                require(site.endswith('.self_attn.attn'),'NATIVE26_DECODER_SITE')
                name=site[:-len('.self_attn.attn')]+'.post_attention_layernorm'
                norm=r.modules[name];norms[site]=norm
                refs,sources=function_identity(norm);self.refs.extend(refs);self.sources[name]=sources
                self.sources[site].extend(frozen)
            o.native26_schemas={FIA}|{x.schema for x in RULES if 'npu_add_rms_norm_bias(' in x.schema}
            require(len(o.native26_schemas)==2,'NATIVE26_EXACT_OPERATOR_CONTRACTS')
            calls=Row26Calls(o,r,norms,baseline=phase!='fault')
            self.geometries=copy.deepcopy(calls.geometries)
            o.alias_profile=calls;o.native_operator_result=calls.operator;calls.install()
            r.attention_contracts.observer=o
        except BaseException:
            o.remove();self.observer=None;raise
        return value

    def stop(self):
        require(self.runtime.attention_contracts.observer is self.observer,'NATIVE26_OBSERVER_OWNER')
        report=super().stop();self.runtime.attention_contracts.observer=None
        report.update(schema='dcat.native-row26-contract.v2',native_library=self.config,geometries=self.geometries)
        report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'})
        return report

    def check_current(self,*,bound=True):
        super().check_current(bound=bound)
        from .native import configuration
        require(configuration()==self.config==self.runtime.native_config,'NATIVE26_STARTUP_CHANGED')
        from .row26_geometry import live
        require({s:live(self.runtime,s) for s in self.layouts}==self.geometries,'NATIVE26_LIVE_GEOMETRY_CHANGED')


def agree(runtime,packet):
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),**packet))
    require(len(rows)==len(runtime.group.members) and {x['rank'] for x in rows}==set(runtime.group.members)
        and all(x['members']==list(runtime.group.members) and x.get('reason') is None for x in rows),
        'NATIVE26_ALL_RANK_REFUSED:'+str(rows))
    require(all(len({fingerprint(x.get(k)) for x in rows})==1 for k in packet if k!='reason'),
        'NATIVE26_ALL_RANK_IDENTITY_OR_FRAME')


def bind(runtime):
    p=runtime.native_row26_contracts;store=runtime.contract_store;reason=None;proof=None;records={}
    try:
        require(runtime.owner is None and not runtime.in_step and p.observer is None,'NATIVE26_BIND_IDLE')
        current(runtime);p.check_current(bound=False)
        require(store.foundation()['status']=='PASS' and p.last_report['phase']=='baseline','NATIVE26_BASELINE')
        proof=review(p.last_report);audit=runtime.audit()
        require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'NATIVE26_AUDIT_NONZERO')
        evidence=dict(inputs=[proof['frames_sha256']],outputs=[p.last_report['sha256']],
            consumer=[proof['sha256']],recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],
            invalidation=[fingerprint(p.sources)])
        trial=copy.deepcopy(store)
        for cid in IDS:
            record=dict(status='PASS',layer=REGISTRY['contracts'][cid]['fixed_layer'],deployment_sha256=store.identity,
                boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],source_identity_sha256=fingerprint(p.sources),
                proofs=evidence,sites=[dict(site_id=s,evidence_sha256=[proof['sha256']]) for s in p.layouts],
                qualification_granted=False,mutation_recovery_tested=False)
            trial.record(cid,record);records[cid]=record
    except Exception as error:reason=str(error) or type(error).__name__
    agree(runtime,dict(reason=reason,frames=None if proof is None else proof['frames_sha256'],sources=fingerprint(p.sources)))
    for cid,record in records.items():store.record(cid,record)
    store.record_role('attention.full_attention_backend',sites=list(p.layouts),proof_sha256=[proof['sha256']])
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources);p.bound_layouts=copy.deepcopy(p.layouts)
    return dict(rank=runtime.rank,bindings={cid:store.bindings[cid] for cid in IDS},qualification_granted=False)


def check_bound(runtime):
    store=runtime.contract_store
    if store.bindings['C30']['status']=='PASS':
        try:runtime.native_row26_contracts.check_current()
        except Exception as error:
            for cid in IDS:store.observe_failure(cid,str(error))
            raise
