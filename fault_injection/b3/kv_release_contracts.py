"""C20 binding from real Engine release receipts and local restoration replies."""
import copy

from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .kv_release_contract_protocol import validate_acks
from .module_contracts import ModuleContracts


class ReleaseContracts(ModuleContracts):
    def begin(self,phase):
        r=self.runtime;current(r)
        require(phase in ('baseline','fault','restored') and (r.owner is not None)==(phase=='fault'),'KV_RELEASE_PHASE')
        require(not r.in_step and not r.audit()['recovery_required'],'KV_RELEASE_IDLE_REQUIRED')
        self.phase=phase;r.kv_release_monitor.begin()
        return dict(rank=r.rank,phase=phase,qualification_granted=False)

    def stop(self):
        report=self.runtime.kv_release_monitor.stop();events=report.pop('events');report.pop('sha256')
        pages=[]
        for offset in range(0,len(events),64):
            page=dict(index=len(pages),events=events[offset:offset+64]);page['sha256']=fingerprint(page);pages.append(page)
        report.update(pages=pages,phase=self.phase,audit=self.runtime.audit())
        report['sha256']=fingerprint(report);self.last_report=report
        return report

    def check_current(self):
        m=self.runtime.kv_release_monitor
        require(m.engine_id==self.bound_engine and m.sources==self.bound_engine_sources
            and m.boot_id==self.runtime.boot_id,'KV_RELEASE_IDENTITY_CHANGED')
        m.source_check(m.sources)


def review(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'}),'KV_RELEASE_REPORT_SHA')
    require(report['complete'] and report['dropped']==0 and report['outstanding']==0,'KV_RELEASE_CAPTURE_INCOMPLETE')
    events=[]
    for i,page in enumerate(report['pages']):
        require(page['index']==i and page['sha256']==fingerprint({k:v for k,v in page.items() if k!='sha256'}),'KV_RELEASE_PAGE_SHA')
        events.extend(page['events'])
    require([e['index'] for e in events]==list(range(len(events))),'KV_RELEASE_EVENT_ORDER')
    tickets={};completed=[]
    for e in events:
        if e['kind'] in ('before_execute','before_free'):
            p=e['payload'];rid=p['request_id'];ack=e['ack']
            require(ack['rank']==report['rank'] and ack['boot_id']==report['boot_id'] and ack['sequence']==p['sequence']
                and ack['request_id']==rid and ack['request_generation']==p['request_generation'] and ack['acknowledged'] is True,
                'KV_RELEASE_LOCAL_TICKET')
            if e['kind']=='before_execute':
                previous=tickets.get(rid)
                require(previous is None or previous['generation']==p['request_generation'] and 'free' not in previous,'KV_RELEASE_GENERATION_REUSE')
                tickets[rid]=dict(generation=p['request_generation'],pages=p['pages'])
            else:
                require(rid in tickets and tickets[rid]['generation']==p['request_generation']
                    and tickets[rid]['pages']==p['pages'] and 'free' not in tickets[rid],'KV_RELEASE_FREE_TICKET')
                require(ack['device_readers_complete'] is True and ack['bytes_restored'] is True
                    and type(ack['request_leases']) is int and ack['request_leases']==0,'KV_RELEASE_LOCAL_RECOVERY')
                tickets[rid].update(free=p,ack=ack)
        elif e['kind']=='release_complete':
            rid=e['request_id'];ticket=tickets.pop(rid,None);body=e['engine_receipt'];payload=body['payload']
            require(ticket is not None and ticket.get('free')==e['free_payload'] and ticket['ack']==e['local_ack'], 'KV_RELEASE_RECEIPT_JOIN')
            require(body['schema']=='dcat.kv-engine-boundary.v1' and body['action']=='after_free'
                and body['engine_id']==report['engine_id'] and body['sources']==report['sources']
                and body['members']==report['members'],'KV_RELEASE_ENGINE_CONTEXT')
            require(payload['allocator_returned'] is True and payload['request_id']==rid and payload['request_generation']==ticket['generation']
                and payload['free_payload']==ticket['free'],'KV_RELEASE_ALLOCATOR_REQUIRED')
            validate_acks(tuple(report['members']),'before_free',ticket['free'],payload['acks'])
            require([r for r in payload['acks'] if r['rank']==report['rank']]==[ticket['ack']],'KV_RELEASE_PEER_LOCAL_JOIN')
            completed.append(dict(request_id=rid,generation=ticket['generation'],pages=ticket['pages'],
                ordinal=body['ordinal'],engine_id=body['engine_id'],members=body['members']))
        else:raise ValueError('KV_RELEASE_UNKNOWN_EVENT')
    require(completed and not tickets,'KV_RELEASE_INCOMPLETE_REQUESTS')
    return dict(calls=completed,sha256=fingerprint(completed),qualification_granted=False)


def bind(runtime):
    p=runtime.kv_release_contracts;reason=None;proof=None;record=None;store=runtime.contract_store
    try:
        current(runtime);require(runtime.owner is None and not runtime.in_step,'KV_RELEASE_BIND_IDLE')
        require(store.foundation()['status']=='PASS' and p.last_report and p.last_report['phase']=='baseline','KV_RELEASE_BASELINE_REQUIRED')
        proof=review(p.last_report);audit=runtime.audit()
        require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'KV_RELEASE_AUDIT_NONZERO')
        m=runtime.kv_release_monitor;m.source_check(m.sources)
        evidence=dict(inputs=[proof['sha256']],outputs=[p.last_report['sha256']],consumer=[proof['sha256']],
            recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],invalidation=[fingerprint(m.sources)])
        record=dict(status='PASS',layer='control',deployment_sha256=store.identity,boot_id=runtime.boot_id,
            inventory_sha256=store.inventory['sha256'],source_identity_sha256=fingerprint(m.sources),proofs=evidence,
            sites=[dict(site_id='Engine.actual_before_free_and_allocator_return',evidence_sha256=[proof['sha256']])],
            mutation_recovery_tested=False,qualification_granted=False)
        copy.deepcopy(store).record('C20',record)
    except Exception as error:reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        proof=None if proof is None else proof['sha256']))
    require(len(rows)==len(runtime.group.members) and {r['rank'] for r in rows}==set(runtime.group.members)
        and all(r['members']==list(runtime.group.members) and r['reason'] is None for r in rows)
        and len({r['proof'] for r in rows})==1,'KV_RELEASE_ALL_RANK_BINDING_REFUSED:'+str(rows))
    store.record('C20',record);p.bound_engine=runtime.kv_release_monitor.engine_id
    p.bound_engine_sources=copy.deepcopy(runtime.kv_release_monitor.sources)
    return dict(rank=runtime.rank,binding=store.bindings['C20'],qualification_granted=False)


def check_bound(runtime):
    if runtime.contract_store.bindings['C20']['status']=='PASS':
        try:runtime.kv_release_contracts.check_current()
        except Exception as error:
            runtime.contract_store.observe_failure('C20',str(error));raise
