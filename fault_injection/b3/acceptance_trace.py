"""Bounded acceptance-only evidence, with distinct writes and reader calls.

This collector does not grant qualification or synthesize missing events. Site
adapters must call each transition at the real producer/consumer/restore point.
It is not connected to the immutable c05 candidate.
"""
import hashlib
import json
import torch

COUNTERS=('observed','eligible','attempted','applied','changed','consumed','restored','failed')


def supported(definition):
    """An implemented proof adapter, not a qualification or live-site verdict."""
    return (definition['kind'] in ('transient','logits','weight','input','attention','sampling','rope','matmul','native_input','native_kv','alias') or
        (definition['kind']=='native_attention' and definition['handler']=='attention_destination') or
        definition['kind']=='vision' or
        (definition['kind']=='communication' and definition['route'] in ('entry','native')) or
        (definition['kind']=='kv' and definition['handler'] in ('key_quant','generic','misdirect')) or
        (definition['kind']=='quant' and definition['handler'] in
         ('saturation','requant','floor','batch','scale_over','scale_transfer','requant_output','accumulation_range')))


def tensor_record(value):
    if not isinstance(value,torch.Tensor):raise ValueError('B3_TRACE_TENSOR_REQUIRED')
    logical=value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    raw=logical.numpy().tobytes()
    return dict(shape=list(value.shape),dtype=str(value.dtype),stride=list(value.stride()),
                logical_bytes=len(raw),logical_sha256=hashlib.sha256(raw).hexdigest())


class AcceptanceTrace:
    def __init__(self,*,mode,rank,owner,generation,recipe_sha256,capacity=8192):
        if mode!='acceptance':raise ValueError('B3_TRACE_ACCEPTANCE_ONLY')
        if type(rank) is not int or rank<0 or not owner or type(generation) is not int or generation<1:
            raise ValueError('B3_TRACE_OWNER_RANK_GENERATION')
        if len(recipe_sha256)!=64 or any(c not in '0123456789abcdef' for c in recipe_sha256):
            raise ValueError('B3_TRACE_RECIPE_SHA')
        if type(capacity) is not int or not 1<=capacity<=65536:raise ValueError('B3_TRACE_CAPACITY')
        self.identity=dict(mode=mode,rank=rank,owner=owner,generation=generation,recipe_sha256=recipe_sha256)
        self.capacity=capacity;self.events=[];self.exhausted=False

    def begin(self,*,site,frame,request_ids,eligible,reason=None):
        if len(self.events)>=self.capacity:
            self.exhausted=True
            raise ValueError('B3_TRACE_CAPACITY_BEFORE_WRITE')
        if (not site or type(frame) is not int or frame<0 or type(eligible) is not bool or
                not request_ids or len(set(request_ids))!=len(request_ids) or
                any(not isinstance(r,str) or not r for r in request_ids)):
            raise ValueError('B3_TRACE_CALL_IDENTITY')
        if not eligible and not reason:raise ValueError('B3_TRACE_SKIP_REASON_REQUIRED')
        event=dict(sequence=len(self.events),site=site,frame=frame,request_ids=list(request_ids),
                   counts={key:0 for key in COUNTERS},reason=reason,reader_calls=0,readers=[])
        event['counts'].update(observed=1,eligible=int(eligible))
        self.events.append(event);return event['sequence']

    def _event(self,index):
        if type(index) is not int or not 0<=index<len(self.events):raise ValueError('B3_TRACE_EVENT_ID')
        return self.events[index]

    def prepare(self,index,original,replacement,reference):
        event=self._event(index);counts=event['counts']
        if counts['eligible']!=1 or counts['attempted']:raise ValueError('B3_TRACE_PREPARE_ORDER')
        counts['attempted']=1
        from .acceptance_semantics import ReferenceValue,record_valid
        if isinstance(reference,ReferenceValue):
            if not record_valid(reference.semantics):
                self.fail(index,'SEMANTIC_REFERENCE_INVALID');raise ValueError('B3_TRACE_SEMANTIC_REFERENCE_INVALID')
            event['semantic_reference']=reference.semantics
            reference=reference.value
        before,after,oracle=map(tensor_record,(original,replacement,reference))
        event.update(original=before,replacement=after,reference=oracle)
        if (after['shape']!=oracle['shape'] or after['dtype']!=oracle['dtype'] or
                after['logical_sha256']!=oracle['logical_sha256']):
            self.fail(index,'REFERENCE_MISMATCH')
            try:
                from .acceptance_diagnostic import reference_failure
                reference_failure(self,index,original,reference,replacement)
            except Exception as error:event['reference_input_diagnostic_error']=type(error).__name__+':'+str(error)
            raise ValueError('B3_TRACE_REFERENCE_MISMATCH')
        counts['changed']=int((before['shape'],before['dtype'],before['logical_sha256'])!=
                              (after['shape'],after['dtype'],after['logical_sha256']))

    def applied(self,index):
        event=self._event(index);c=event['counts']
        if c['attempted']!=1 or c['applied'] or c['failed']:raise ValueError('B3_TRACE_APPLY_ORDER')
        c['applied']=1

    def consumed(self,index,reader):
        event=self._event(index);c=event['counts']
        if c['applied']!=1 or c['restored'] or not reader:raise ValueError('B3_TRACE_CONSUMER_ORDER')
        c['consumed']=1;event['reader_calls']+=1
        if reader not in event['readers']:event['readers'].append(reader)

    def restored(self,index,original,*,boundary):
        event=self._event(index);c=event['counts']
        if c['consumed']!=1 or c['restored'] or not boundary:raise ValueError('B3_TRACE_RESTORE_ORDER')
        after=tensor_record(original);event['recovery']=dict(boundary=boundary,**after)
        before=event['original']
        if (before['shape'],before['dtype'],before['logical_sha256'])!=(after['shape'],after['dtype'],after['logical_sha256']):
            self.fail(index,'RESTORE_MISMATCH');raise ValueError('B3_TRACE_RESTORE_MISMATCH')
        c['restored']=1

    def fail(self,index,reason):
        event=self._event(index);event['counts']['failed']=1
        if not event.get('first_failure'):event['first_failure']=reason

    def document(self):
        totals={k:sum(e['counts'][k] for e in self.events) for k in COUNTERS}
        complete=(not self.exhausted and bool(self.events) and totals['failed']==0 and
                  totals['eligible']==totals['attempted']==totals['applied']==totals['consumed']==totals['restored'])
        # Zero eligible is legitimate only with explicit site/rank guards;
        # the qualification reviewer must separately prove group ownership.
        result=dict(schema='dcat.b3.acceptance.trace.v1',identity=self.identity,
                    count_basis=getattr(self,'count_basis','application_event'),request_attribution='frame_members',
                    events=self.events,counts=totals,capacity_exhausted=self.exhausted,
                    complete=complete,qualification_granted=False)
        result['sha256']=hashlib.sha256(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        return result

    def summary(self):
        doc=self.document();doc['event_count']=len(doc.pop('events'));return doc

    def page(self,cursor=0,limit=128):
        if type(cursor) is not int or not 0<=cursor<=len(self.events) or type(limit) is not int or not 1<=limit<=128:
            raise ValueError('B3_TRACE_CURSOR_RANGE')
        stop=min(cursor+limit,len(self.events))
        return dict(identity=self.identity,cursor=cursor,next_cursor=stop if stop<len(self.events) else None,
                    events=self.events[cursor:stop],summary=self.summary())
