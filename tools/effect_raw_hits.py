"""Read existing product site events at the real logits boundary; never inject."""


class ProductHitReader:
    def __init__(self,worker,mechanism):
        self.worker=worker;self.mechanism=mechanism;self.events=None;self.offset=0;self.serial=0
        self.capture_stage='sampler' if mechanism=='external.row24_exponential_noise' else 'logits'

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
        current={i['request_id']:i for i in identities};rows=[];ineligible=[]
        for event in events[self.offset:]:
            self.serial+=1
            if not event.get('eligible') and self.mechanism not in ('41.tail_column','quant.batch_shared_scale','28.fia.query_partition_proxy'):continue
            ids=event.get('request_ids')
            if not ids or any(rid not in current for rid in ids):raise ValueError('EFFECT_SITE_REQUEST_JOIN_UNPROVEN')
            if not isinstance(event.get('site'),str):raise ValueError('EFFECT_SITE_NAME_REQUIRED')
            item=dict(site=event['site'],call_serial=self.serial,applied=bool(event.get('applied')),
                requests=[dict(logical_request=current[rid]['logical_request'],generation_position=current[rid]['position']) for rid in ids])
            if self.capture_stage=='sampler':
                if not (event.get('consumed') is True and event.get('restored') is True
                        and event.get('failed') is False and event.get('sampling_score_is_probability') is False
                        and event.get('sampling_probability_unchanged_before_division') is True):
                    raise ValueError('EFFECT_REAL_SAMPLING_SCORE_CONSUMER_UNPROVEN')
                item['sampling_evidence']={k:event.get(k) for k in ('before_sha256','consumer_input_sha256',
                    'restored_sha256','sampling_score_sha256','model_probability_sha256','changed_elements')}
                proof=item['sampling_evidence']
                if (any(not isinstance(proof[k],str) or len(proof[k])!=64 for k in proof if k!='changed_elements')
                        or proof['before_sha256']!=proof['restored_sha256']
                        or type(proof['changed_elements']) is not int or proof['changed_elements']<=0):
                    raise ValueError('EFFECT_SAMPLING_VALUE_OR_RESTORE_UNPROVEN')
                proof['score_changed_elements']=event.get('paired_output',{}).get('changed_elements')
                # A zero probability divided by modified q is still zero. The
                # real write/read/restore is a hit even when this score did not
                # change. Request-level effect is checked separately.
                if type(proof['score_changed_elements']) is not int or proof['score_changed_elements']<0:
                    raise ValueError('EFFECT_SAMPLING_SCORE_CHANGE_UNPROVEN')
            if self.mechanism=='quant.batch_shared_scale':
                if type(event.get('batch_frame')) is not int or event.get('method') not in ('_forward_prefill','_forward_decode'):
                    raise ValueError('EFFECT_BATCH_REAL_FRAME_UNPROVEN')
                item.update(batch_frame=event['batch_frame'],method=event['method'])
            if not event.get('eligible'):
                item.update(reason=event.get('reason'),failed=event.get('failed'))
                ineligible.append(item)
            else:rows.append(item)
        self.offset=len(events)
        result=dict(status='ACTUAL_SITE_EVENTS',hits=rows)
        if self.mechanism=='41.tail_column':
            result.update(execution_scope='KV_PAGED_DECODE',ineligible_calls=ineligible)
        if self.mechanism=='quant.batch_shared_scale':
            result.update(execution_scope='BATCH_REAL_DECODE_FRAMES',ineligible_calls=ineligible)
        if self.mechanism=='28.fia.query_partition_proxy':
            result.update(execution_scope='FRESH_PREFILL_QUERY_PARTITION',ineligible_calls=ineligible)
        session=getattr(getattr(lease.provider,'observer',None),'session',None)
        if getattr(session,'visual',False):
            feature=getattr(session,'feature',None)
            if feature is None or not getattr(feature,'identifier',None):
                raise ValueError('EFFECT_VISUAL_FEATURE_UNPROVEN')
            matching=[i for i in identities if i.get('runtime_image_identifiers')==[str(feature.identifier)]]
            if len(matching)!=1 or not matching[0].get('image_identifiers'):
                raise ValueError('EFFECT_VISUAL_RUNTIME_CONTENT_JOIN_UNPROVEN')
            result.update(execution_scope='VISUAL_ENCODER_PREFILL',image_identifiers=matching[0]['image_identifiers'],
                runtime_image_identifiers=[str(feature.identifier)])
        return result
