"""Bounded read-only expert code preflight in the native Qwen4 test instance.

No fault entry point. Startup reads only sealed whole-owner packets, in
order, before accepting workload. The final pass reads originals alone.
Neither pass retains weight data or infers that an expert consumed a fault.
"""
from collections import Counter
import os
from pathlib import Path

from .service_discovery import ReadOnlyWorker, check, final_request
from .service_replicas import launch, natural, ordered_workers
from .service_ep_scale_preflight import operation, preflight_payload
from fault_injection.b3.environment import fingerprint

MODE = 'q4-ep-code-preflight'
STAGE = 'inspect_packed_codes'


def packets(facts):
    layers=facts['layers']
    ids=[x['layer'] for x in layers]
    check(ids and all(map(natural,ids)) and sorted(set(ids))==ids and
          facts['encoding']=='W4A8_DYNAMIC' and all(
              x['storage_form']=='packed_w4' and set(x['operands'])=={'w13','w2'} for x in layers),
          'EP_CODE_LAYOUT')
    # One RPC has the regular transport deadline. This only partitions
    # observation; it never partitions a write or an undo snapshot.
    return [ids[i:i+2] for i in range(0,len(ids),2)]


def _context(worker, row):
    identity=worker._dcat_service_identity
    r=identity['replica']
    cache,reason=worker._dcat_projection_cache
    check(not reason and cache is not None and cache.expert_formats=={'W4A8_DYNAMIC'}
          and identity['profile']=='q4' and r['run']==row['run']==launch()
          and r['rank']==row['rank']==identity['rank'] and identity['boot']==row['boot']
          and len(r['ep'])==len(r['dp'])==2 and len(r['tp'])==1 and identity['eager']
          and identity['plugin'] is identity['measure'] is False
          and getattr(worker.model_runner,'execute_model_state',None) is None,'EP_CODE_WORKER')
    return cache,worker.model_runner,identity,identity['boot']


def originals(args,facts):
    """Check the physical byte sequence again after requests, without re-encoding."""
    from fault_injection.b3.service_reload_evidence import bytes_of
    from fault_injection.b3.service_expert_storage import bound_expert_slots
    cache,runner,identity,epoch=args
    def live():
        view=cache.view(runner,identity,epoch)
        record=bound_expert_slots(cache,identity,view['binding'],runner.vllm_config.model_config.hf_text_config)
        check(fingerprint(record)==fingerprint(facts),'EP_CODE_BINDING')
    live()
    records=[]
    for layer in facts['layers']:
        pin=cache.pins['experts',layer['layer']]
        fields={k:v for k,v,_ in pin.pointers}
        for role in ('w13','w2'):
            key=role+'_weight'
            receipt=bytes_of(fields[key],expert_weight=True)
            check(receipt['nbytes']==layer['operands'][role]['weight_bytes']
                  and (receipt['format']==29 and receipt['packed_nz_int32'] is True
                       or fields[key].device.type=='cpu' and receipt['format']=='cpu'),
                  'EP_CODE_RECHECK')
            records.append((layer['layer'],key,receipt['nbytes'],receipt['sha256']))
    live()
    return records


class CodeWorker:
    def dcat_service(self,stage,data):
        import torch
        check(os.environ.get('DCAT_DISCOVERY_EP')==MODE
              and os.environ.get('DCAT_DISCOVERY_FINAL')=='before_stop'
              and os.environ.get('DCAT_DISCOVERY_SCOPE')=='catalogue'
              and os.environ.get('DCAT_DISCOVERY_DIR')=='/evidence','EP_CODE_ENV')
        folder=Path('/evidence')/(launch()+'-api-0')
        cursor=getattr(self,'_dcat_code_cursor',None)
        if stage==STAGE:
            from fault_injection.b3.service_expert_domain import W4_CODE, inspect_owner
            check(type(data) is dict and set(data)=={'boots','index','operation'}
                  and natural(cursor) and natural(data['index']) and cursor==data['index']
                  and data['operation']==operation(launch(),'startup',getattr(self,'_dcat_discovery_port',None))
                  and not (folder/'discovery-startup.json').exists(),'EP_CODE_PACKET')
            facts=self._dcat_code_slots
            batches=packets(facts)
            check(cursor<len(batches),'EP_CODE_DUPLICATE')
            self._dcat_code_cursor='incomplete'
            row=ReadOnlyWorker.dcat_service(self,'status',dict(boots=data['boots']))
            check(row['report']==dict(idle=True,pins=0) and row['trace'] is row['binding'] is None,
                  'EP_CODE_ACTIVE')
            with torch.inference_mode():
                torch.npu.synchronize()
                report=inspect_owner(*_context(self,row),expected=facts,name=W4_CODE,
                        operation=data['operation'],payload_limit=65536,layers=batches[cursor])
                torch.npu.synchronize()
            self._dcat_code_cursor=cursor+1
            return dict(row,stage=stage,index=cursor,proposal=report)
        row=ReadOnlyWorker.dcat_service(self,stage,preflight_payload(self,stage,data))
        if stage!='resolve':
            return row
        args=_context(self,row)
        facts=row['projection_inventory']['expert_slots']
        batches=packets(facts)
        if cursor is None:
            check(not (folder/'discovery-startup.json').exists(),'EP_CODE_LATE_START')
            self._dcat_code_slots=facts
            self._dcat_code_cursor=0
        else:
            check(cursor==len(batches) and fingerprint(facts)==fingerprint(self._dcat_code_slots),
                  'EP_CODE_INCOMPLETE')
            marker=final_request(folder)
            check(marker.is_file() and not marker.is_symlink() and marker.stat().st_size==0,
                  'EP_CODE_MARKER')
            self._dcat_code_cursor='incomplete'
            with torch.inference_mode():
                torch.npu.synchronize()
                row['expert_code_readback']=originals(args,facts)
                torch.npu.synchronize()
            self._dcat_code_cursor='complete'
        return row


async def collect(controller,rows):
    """One call per packet, one result per actual member. No retry on ambiguity."""
    items=packets(rows[0]['projection_inventory']['expert_slots'])
    for row in rows:
        check(packets(row['projection_inventory']['expert_slots'])==items,'EP_CODE_SPLIT')
        row['expert_codes']=[]
    groups=tuple(controller.groups[i] for i in (0,1))
    for i in range(len(items)):
        replies=await controller._collect(STAGE,dict(boots=controller.boots,index=i,
                                          operation=operation(controller.front['run'],'startup',controller.front.get('port'))))
        ordered=ordered_workers(replies,groups,controller.boots)
        for row,(_,rank,receipt) in zip(rows,ordered,strict=True):
            check(rank==row['rank'] and natural(receipt['index']) and receipt['index']==i,
                  'EP_CODE_REPLY')
            row['expert_codes'].append(receipt['proposal'])


def reconcile(census,view,*,startup=None):
    from .service_replicas import merge_views
    from .service_replica_target import expert_proposals
    from fault_injection.b3.service_expert_domain import W4_CODE
    run=census['run']
    phase='startup' if startup is None else 'before_stop'
    start=view if startup is None else startup
    roster=merge_views([start])
    check(census==(roster if startup is None else merge_views([view],startup=[start]))
          and roster['run']==run and roster['apis']==[0] and roster['api_count']==1
          and roster['profile']=='q4' and roster['width']==1 and roster['port']==census['port']
          and roster['development_only'] and not roster['control_enabled']
          and start['phase']=='startup' and start['operation']==operation(run,'startup',roster['port'])
          and census['phase']==view['phase']==phase and view['operation']==operation(run,phase,census['port'])
          and start['identity']==view['identity'],'EP_CODE_SCOPE')
    rows=start['sites']
    items=packets(rows[0]['projection_inventory']['expert_slots'])
    check(all(len(r['expert_codes'])==len(items) and
              packets(r['projection_inventory']['expert_slots'])==items for r in rows),'EP_CODE_COVERAGE')
    counts=[Counter() for _ in rows]
    stamps=[]
    logical=0
    for i,layers in enumerate(items):
        reports=[r['expert_codes'][i] for r in rows]
        result=expert_proposals(roster,start['identity'],rows,reports,operation=start['operation'],
                                name=W4_CODE,layers=layers)
        stamps.append(result['group_sha256'])
        logical+=result['logical_projections']
        for count,r in zip(counts,result['by_rank'],strict=True):
            count.update({k:n for k,n in r.items() if k!='rank'})
    if startup is not None:
        for r,last in zip(rows,view['sites'],strict=True):
            expected=[]
            for packet in r['expert_codes']:
                for row in packet['records']:
                    for role in ('w13','w2'):
                        key=role+'_weight'
                        original=row['fields'][role][key]
                        expected.append([row['layer'],key,original['nbytes'],original['before']])
            check(r['rank']==last['rank'] and
                  r['projection_inventory']['expert_slots']==last['projection_inventory']['expert_slots']
                  and fingerprint(expected)==fingerprint(last['expert_code_readback']),'EP_CODE_DRIFT')
    return dict(operation=view['operation'],name=W4_CODE,logical_projections=logical,
                by_rank=[dict(rank=r['rank'],**v) for r,v in zip(rows,counts,strict=True)],
                packets=len(items),group_sha256=fingerprint(stamps),all_expert_layers=True,
                matched_after_workload=startup is not None,actual_writes=0,actual_consumption=None,
                write_authorized=False,recovery_proven=False,qualification_granted=False)
