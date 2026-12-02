"""Observe real QMM reads of a held weight-scale write; never write or restore.

Hit locations are reader locations, not repeated region writes. The final
provider receipt separately supplies the persistent-write counters.
"""


class PersistentScaleHitReader:
    def __init__(self, worker, mechanism):
        if mechanism not in ('external.row21_param_perturb','external.row2_faulty_requant','external.row2_param_perturb'):
            raise ValueError('EFFECT_PERSISTENT_READER_NOT_ADAPTED')
        self.worker=worker;self.mechanism=mechanism;self.events=None;self.offset=0;self.serial=0

    def provider(self):
        runtime=getattr(self.worker,'_demoncat_worker_fault_runtime',None)
        lease=getattr(runtime,'_leases',{}).get(self.mechanism)
        return getattr(lease,'provider',None)

    def begin(self):
        provider=self.provider();events=getattr(provider,'requests',None)
        self.events=events;self.offset=len(events) if isinstance(events,list) else 0;self.serial=0

    def read(self,identities):
        p=self.provider()
        if p is None:return dict(status='NO_ACTIVE_MECHANISM_LEASE',hits=[])
        events=getattr(p,'requests',None);regions=getattr(p,'regions',None)
        if not isinstance(events,list) or regions is None:raise ValueError('EFFECT_PERSISTENT_READERS_MISSING')
        if events is not self.events:self.events=events;self.offset=0
        if self.offset>len(events):raise ValueError('EFFECT_PERSISTENT_READERS_RESET')
        writes=regions.snapshot()['events'];current={i['request_id']:i for i in identities};hits=[]
        for event in events[self.offset:]:
            self.serial+=1;rid=event.get('request_id')
            if rid not in current:raise ValueError('EFFECT_PERSISTENT_REQUEST_JOIN_UNPROVEN')
            if (not writes or any(w.get('applied')!=1 or w.get('consumed')!=1 or w.get('failed')!=0 for w in writes)
                    or event.get('consumer')!='npu::npu_quant_matmul'
                    or event.get('device_read_complete') is not True
                    or event.get('consumed_changed_scale' if self.mechanism=='external.row21_param_perturb'
                                 else 'consumed_changed_body') is not True
                    or (self.mechanism!='external.row21_param_perturb' and event.get('scale_reader_proven') is not True)
                    or not event.get('input_before_sha256') or not event.get('input_after_sha256')
                    or not isinstance(getattr(p,'label',None),str)):
                raise ValueError('EFFECT_PERSISTENT_REAL_CONSUMER_UNPROVEN')
            i=current[rid]
            hits.append(dict(site=p.label,call_serial=self.serial,applied=True,
                event_kind='ACTUAL_READER_OF_HELD_WRITE',persistent_write_count=len(writes),
                requests=[dict(logical_request=i['logical_request'],generation_position=i['position'])]))
        self.offset=len(events)
        return dict(status='ACTUAL_SITE_EVENTS',execution_scope='PERSISTENT_WEIGHT_READER',hits=hits)
