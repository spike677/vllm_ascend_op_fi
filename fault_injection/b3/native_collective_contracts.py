"""C25 observations at the frozen Native HCCL interposer, distinct from C24."""
import copy
import hashlib
import inspect
from pathlib import Path
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .collective_contracts import CollectiveContracts, backend
from .collective_contract_observer import CollectiveObserver
from .collective_contract_join import review_pages
from .collective_reference import fixture, reference
from .contract_dataflow import capture_events
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current, require, ZERO
from .module_contracts import ModuleContracts
from .native_hccl_evidence import Evidence, LIBRARY_SHA, validate_log
from .native_region_probe import digest

NAME='b3.row38.communication_quant.native'
COMMUNICATION_SHA='585ba1f95dda8393e592ce0926368e454e4e536039eebdc47676272c926fe65d'


class NativeCollectiveContracts(CollectiveContracts):
    def begin(self,phase):
        r=self.runtime;current(r)
        require(phase in ('baseline','fault','restored') and (r.owner is not None)==(phase=='fault'),
            'NATIVE_COLLECTIVE_PHASE')
        require(not r.in_step and self.observer is None and all(getattr(r,n).observer is None for n in
            ('module_contracts','quant_contracts','parameter_contracts','logits_contracts','vision_contracts',
             'rope_contracts','sampling_contracts','collective_contracts','attention_contracts','alias_contracts','kv_backend_contracts')),
            'NATIVE_COLLECTIVE_BUSY')
        require(not r.audit()['recovery_required'],'NATIVE_COLLECTIVE_RECOVERY_REQUIRED')
        self.phase=phase;self.recipe_name=r.recipe['name'] if phase=='fault' else None
        require(phase!='fault' or self.recipe_name==NAME,'NATIVE_COLLECTIVE_FAULT_SCOPE')
        pairs=r.target_cache.get(NAME,[])
        require(pairs==[('@tp',r.comm_group)],'NATIVE_COLLECTIVE_TARGET')
        self.native=r.hccl_native;self.evidence=Evidence(self.native)
        self.native_library_object=self.native.lib
        self.backend=backend(r);group,wrapper,original,communicator,distributed=self.backend
        import vllm.distributed.parallel_state as ps
        from .communication import NativeHCCL,reduce
        require(type(self.native) is NativeHCCL and ps._groups[group.unique_name]() is group,
            'NATIVE_COLLECTIVE_ACTUAL_BACKEND')
        self.refs=[];sources=[]
        for obj,name in ((group,'all_reduce'),(group,'_all_reduce_out_place'),(group.device_communicator,'all_reduce'),
                (torch.distributed,'all_reduce'),(ps,'all_reduce'),(NativeHCCL,'run')):
            fn=getattr(obj,name);target=getattr(fn,'__func__',fn)
            self.refs.append((obj,name,target,getattr(fn,'__self__',None)))
            path=inspect.getsourcefile(target);require(path,'NATIVE_COLLECTIVE_SOURCE')
            sources.append(dict(source_path=path,source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()))
        require(hashlib.sha256(Path(inspect.getsourcefile(reduce)).read_bytes()).hexdigest()==COMMUNICATION_SHA,
            'NATIVE_COLLECTIVE_FROZEN_WRAPPER')
        sources.append(dict(source_path=str(self.evidence.library),source_sha256=LIBRARY_SHA))
        self.sources={'@tp':sources};self.role_sites={'tp.native':['@tp']}
        self.context=dict(members=list(group.ranks),group_name=group.unique_name,custom_op=bool(group.use_custom_op_call))
        self.active_sites=sorted(r.indices) if phase=='fault' else []
        o=CollectiveObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        o.configure(*self.backend,phase=='fault',custom=ps.all_reduce,native=self.evidence)
        self.observer=o
        # Use the existing runtime observation scope; do not modify Runtime or
        # replace its dispatch, native arm or restoration implementation.
        r.collective_contracts.observer=o
        return dict(rank=r.rank,phase=phase,capture_id=o.capture_id,binding_granted=False)

    def stop(self):
        require(self.runtime.collective_contracts.observer is self.observer,'NATIVE_COLLECTIVE_OBSERVER_OWNER')
        report=ModuleContracts.stop(self)
        self.runtime.collective_contracts.observer=None
        report.update(schema='dcat.native-collective-contract.v1',context=self.context,
            counts=None if self.phase!='fault' else {s:self.runtime.counts[i].detach().cpu().tolist()
                for s,i in self.runtime.indices.items()})
        report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'})
        return report

    def check_current(self,*,bound=True):
        super().check_current(bound=bound)
        require(self.runtime.hccl_native is self.native and self.native.lib is self.native_library_object
            and self.native.sha==LIBRARY_SHA,'NATIVE_COLLECTIVE_LIBRARY_OBJECT_CHANGED')
        import os
        require(Path(os.environ.get('DCAT_B3_HCCL_LIBRARY',''))==self.evidence.library
            and os.environ.get('DCAT_B3_HCCL_SHA256')==LIBRARY_SHA
            and os.environ.get('DCAT_B3_HCCL_ENTRY_AUDIT')=='1'
            and Path(os.environ.get('DCAT_B3_HCCL_AUDIT_DIR',''))==self.evidence.path.parent,
            'NATIVE_COLLECTIVE_STARTUP_CHANGED')


def review(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'}),'NATIVE_COLLECTIVE_REPORT_SHA')
    require(report['complete'] and not report['errors'],'NATIVE_COLLECTIVE_INCOMPLETE')
    fault=report['phase']=='fault';proof=review_pages(report['pages'],fault)
    events=capture_events(report['pages']);calls={}
    for e in events:
        if e['kind']=='collective_begin':calls[(e['frame'],e['call'])]=dict(begin=e)
        elif e['kind'] in ('collective_native','collective_native_released','collective_end'):
            key=(e['frame'],e['call']);require(key in calls,'NATIVE_COLLECTIVE_CALL_MISSING')
            require(e['kind'] not in calls[key],'NATIVE_COLLECTIVE_DUPLICATE_PROOF');calls[key][e['kind']]=e
    require(len(calls)==len(proof['calls']),'NATIVE_COLLECTIVE_CALL_COVERAGE')
    for parts in calls.values():
        require(set(parts)=={'begin','collective_native','collective_native_released','collective_end'},
            'NATIVE_COLLECTIVE_SYMBOL_OR_DISARM_MISSING')
        b=parts['begin'];p=parts['collective_native']['proof'];a=parts['collective_native_released']['audit']
        count=1
        for n in b['inputs'][0]['shape']:count*=n
        validate_log(p['log'],fault=fault,count=count)
        require(p['library_sha256']==a['library_sha256']==LIBRARY_SHA and a['state']==a['buffer_bytes']==0,
            'NATIVE_COLLECTIVE_ELF_OR_DISARM')
        require(b['members']==report['context']['members'] and b['group_name']==report['context']['group_name'],
            'NATIVE_COLLECTIVE_GROUP')
        require(b['sequence']<parts['collective_native']['sequence']<parts['collective_native_released']['sequence']
            <parts['collective_end']['sequence'],'NATIVE_COLLECTIVE_ORDER')
        if fault:
            require(isinstance(p['quantized_sha256'],str) and len(p['quantized_sha256'])==64
                and p['quantized_sha256']==p['reference_sha256'],'NATIVE_COLLECTIVE_REFERENCE')
    if fault:
        require(report['recipe_name']==NAME and report['active_sites']==['@tp'] and report['counts']
            and all(c[0]==c[1]>0 and c[2]==0 for c in report['counts'].values()),'NATIVE_COLLECTIVE_COUNTS')
    return dict(proof,native_proof_sha256=fingerprint(list(calls.values())))


def private_probe(p):
    r=p.runtime
    with _disable_current_modes():
        before=fixture();value=before.to(r.model_device);operand=value.clone()
        offset=p.evidence.offset()
        result,raw=p.native.run(operand,p.backend[2],capture=True)
        expected=reference(before,'signed_zero')
        require(raw['quantized'] is not None and digest(raw['quantized'])==digest(expected),'NATIVE_COLLECTIVE_PRIVATE_QUANT')
        require(digest(result)==digest(expected*len(r.group.members)),'NATIVE_COLLECTIVE_PRIVATE_SUM')
        require(digest(value)==digest(before),'NATIVE_COLLECTIVE_PRIVATE_CALLER_MUTATED')
        # Native.run has already disarmed; validate its persistent original log.
        with p.evidence.path.open('rb') as stream:stream.seek(offset);data=stream.read((1<<20)+1)
        import json
        require(len(data)<=1<<20,'NATIVE_COLLECTIVE_PRIVATE_LOG_BUDGET')
        logs=validate_log([json.loads(x) for x in data.splitlines()],fault=True,count=before.numel())
        audit=p.evidence.released()
    return dict(status='PRIVATE_NATIVE_HCCL_PASSED',input_sha256=digest(before),quantized_sha256=digest(expected),
        output_sha256=digest(result),log=logs,audit=audit,model_operand_used=False,qualification_granted=False)


def agree(runtime,packet):
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),**packet))
    require(len(rows)==len(runtime.group.members) and {x['rank'] for x in rows}==set(runtime.group.members)
        and all(x['members']==list(runtime.group.members) and x.get('reason') is None for x in rows),
        'NATIVE_COLLECTIVE_ALL_RANK_REFUSED:'+str(rows))
    for key in packet:
        if key!='reason':require(len({fingerprint(x.get(key)) for x in rows})==1,'NATIVE_COLLECTIVE_ALL_RANK_'+key)


def bind(runtime):
    p=runtime.native_collective_contracts;store=runtime.contract_store;reason=None;proof=None
    try:
        require(runtime.owner is None and not runtime.in_step and p.observer is None,'NATIVE_COLLECTIVE_BIND_IDLE')
        current(runtime);p.check_current(bound=False)
        require(store.foundation()['status']=='PASS' and p.last_report['phase']=='baseline','NATIVE_COLLECTIVE_BASELINE')
        proof=review(p.last_report);audit=runtime.audit()
        require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'NATIVE_COLLECTIVE_BIND_AUDIT')
    except Exception as error:reason=str(error) or type(error).__name__
    agree(runtime,dict(reason=reason,frames=None if proof is None else proof['frame_sha256'],sources=fingerprint(p.sources)))
    probe=None;reason=None
    try:
        probe=private_probe(p)
        audit=runtime.audit()
        require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'NATIVE_COLLECTIVE_POST_PROBE_AUDIT')
    except Exception as error:reason=str(error) or type(error).__name__
    agree(runtime,dict(reason=reason,probe=None if probe is None else {k:probe[k] for k in
        ('status','input_sha256','quantized_sha256','output_sha256')}))
    evidence=dict(inputs=[proof['frame_sha256']],outputs=[p.last_report['sha256']],
        consumer=[proof['native_proof_sha256'],fingerprint(probe)],recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],
        invalidation=[fingerprint(p.sources)])
    record=dict(status='PASS',layer=REGISTRY['contracts']['C25']['fixed_layer'],deployment_sha256=store.identity,
        boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],proofs=evidence,source_identity_sha256=fingerprint(p.sources),
        sites=[dict(site_id='@tp',evidence_sha256=[proof['native_proof_sha256']])],mutation_recovery_tested=False,qualification_granted=False)
    copy.deepcopy(store).record('C25',record);store.record('C25',record)
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources);p.private_probe=probe
    return dict(rank=runtime.rank,binding=store.bindings['C25'],private_probe=probe,qualification_granted=False)


def check_bound(runtime):
    if runtime.contract_store.bindings['C25']['status']=='PASS':
        try:runtime.native_collective_contracts.check_current()
        except Exception as error:runtime.contract_store.observe_failure('C25',str(error));raise
