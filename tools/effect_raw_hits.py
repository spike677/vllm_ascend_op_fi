"""Read existing product site events at the real logits boundary; never inject."""


class ProductHitReader:
    def __init__(self,worker,mechanism):
        self.worker=worker;self.mechanism=mechanism;self.events=None;self.offset=0;self.serial=0

    def _site_events(self):
        runtime=getattr(self.worker,'_demoncat_worker_fault_runtime',None)
        lease=getattr(runtime,'_leases',{}).get(self.mechanism)
        if lease is None:return None,None
        observer=getattr(lease.provider,'observer',None)
        session=getattr(observer,'session',None)
        site=getattr(session,'site',None) if session is not None else getattr(observer,'site',None)
        return lease,getattr(site,'events',None)

    def begin(self):
        # Events from previous phases belong to different real requests. Snapshot
        # their boundary before any request for this phase is submitted.
        _,events=self._site_events()
        self.events=events if isinstance(events,list) else None
        self.offset=len(events) if isinstance(events,list) else 0
        self.serial=0

    def read(self,identities):
        lease,events=self._site_events()
        if lease is None:return dict(status='NO_ACTIVE_MECHANISM_LEASE',hits=[])
        if not isinstance(events,list):return dict(status='SITE_EVENT_BOUNDARY_NOT_ADAPTED',hits=[])
        if self.events is not events:self.events=events;self.offset=0
        if self.offset>len(events):raise ValueError('EFFECT_SITE_EVENTS_RESET_WITHOUT_NEW_OBJECT')
        current={i['request_id']:i for i in identities};rows=[]
        for event in events[self.offset:]:
            self.serial+=1
            if not event.get('eligible'):continue
            ids=event.get('request_ids')
            if not ids or any(rid not in current for rid in ids):raise ValueError('EFFECT_SITE_REQUEST_JOIN_UNPROVEN')
            if not isinstance(event.get('site'),str):raise ValueError('EFFECT_SITE_NAME_REQUIRED')
            rows.append(dict(site=event['site'],call_serial=self.serial,applied=bool(event.get('applied')),
                requests=[dict(logical_request=current[rid]['logical_request'],generation_position=current[rid]['position']) for rid in ids]))
        self.offset=len(events)
        return dict(status='ACTUAL_SITE_EVENTS',hits=rows)
