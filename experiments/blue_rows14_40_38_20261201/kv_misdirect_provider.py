"""Real request-owned K/V destination fault, with the existing release barrier."""
from external_kv_v2_example import KVProvider
from kv_rows_provider import Row14Provider,outside_digest
from kv_byte_audit import KVByteAudit
from fault_injection.engines.kv_quant_loss import slot_intervals
from fault_injection.engines.region_lease import exact
from fault_injection.sites.mla28 import require,fingerprint
import torch


def choose_destination(history,source,held,block_size,mode):
    require(mode in ('in_block_offset','cross_block'),'ROW40_UNKNOWN_MODE')
    require(history and history[-1]==source and len(set(history))==len(history),'ROW40_REQUEST_SLOT_HISTORY_INVALID')
    candidates=[s for s in history[:-1] if s not in held and
                ((s//block_size==source//block_size) if mode=='in_block_offset' else (s//block_size!=source//block_size))]
    require(bool(candidates),'ROW40_NO_PREVIOUS_OWNED_UNLEASED_SLOT')
    return candidates[0]


class Row40Provider(Row14Provider):
    def __init__(self,worker,model,worker_identity,*,mechanism,region_kind):
        modes={'external.row40_in_block':'in_block_offset','external.row40_cross_block':'cross_block'}
        require(mechanism in modes,'ROW40_UNKNOWN_MODE')
        modules=dict(model.named_modules())
        require(all(n in modules and type(getattr(modules[n],'impl',None)).__name__=='AscendAttentionBackendImpl'
                    for n in worker._v2_weight_example_context['census']['full_attention_modules']),'KV_TARGET_LAYER_NOT_FULL_ATTENTION')
        KVProvider.__init__(self,worker,model,worker_identity,mechanism=mechanism,region_kind=region_kind)
        self.mode=modes[mechanism];self.call_events=[];self.sequence=0;self.peak_bytes=0;self.pre_observer=None
        self.histories={};self.pending={}

    def before_writer(self,name,impl,arguments):
        require(name not in self.pending,'ROW40_NESTED_WRITER_UNREVIEWED')
        k,v=impl.key_cache,impl.value_cache
        require(k.ndim==v.ndim==4 and k.shape==v.shape and k.is_contiguous() and v.is_contiguous()
                and k.dtype==v.dtype==torch.bfloat16,'ROW40_KV_LAYOUT')
        slots=self.slots(arguments);pages,factor=self.owned(k);slot_intervals(slots,k.shape[1],k.shape[0],pages)
        history=self.histories.setdefault((self.current_request,name),[])
        require(not set(slots)&set(history),'ROW40_LEGAL_SLOT_REWRITE_REFUSED')
        history.extend(slots);source=slots[-1]
        held={e['kernel_page']*k.shape[1]+e['start'] for key,e in self.regions.entries.items() if key.startswith(name+'|')}
        try:destination=choose_destination(history,source,held,k.shape[1],self.mode)
        except RuntimeError as error:
            if str(error)!='ROW40_NO_PREVIOUS_OWNED_UNLEASED_SLOT':raise
            self.pending[name]=dict(inapplicable=str(error),source=source,slots=slots)
            return
        slot_intervals([source,destination],k.shape[1],k.shape[0],pages)
        page,offset=divmod(source,k.shape[1])
        self.pending[name]=dict(source=source,destination=destination,slots=slots,factor=factor,
            old_key=k[page,offset:offset+1].detach().clone(),old_value=v[page,offset:offset+1].detach().clone())

    def after_writer(self,name,impl,arguments):
        p=self.pending.pop(name);k,v=impl.key_cache,impl.value_cache;block=k.shape[1]
        if p.get('inapplicable'):
            self.sequence+=1
            self.call_events.append(dict(site=name,request_id=self.current_request,sequence=self.sequence,observed=1,eligible=0,attempted=0,applied=0,changed=0,changed_elements=0,consumed=0,restored=0,failed=0,regions=[],source_slot=p['source'],slot_mapping=p['slots'],inapplicable=p['inapplicable']))
            return
        for key in list(self.regions.entries):
            if key.startswith(name+'|'):self.regions.acknowledge_disjoint_writer(key)
        source,destination=p['source'],p['destination'];sp,so=divmod(source,block);dp,do=divmod(destination,block)
        intervals=slot_intervals([source,destination],block,k.shape[0],self.owned(k)[0])
        used=sum(e['tensor'].numel()*e['tensor'].element_size() for e in self.regions.entries.values())
        audit=KVByteAudit(k,v,intervals,intervals,held_bytes=used,new_bytes=4*k.shape[-2]*k.shape[-1]*k.element_size(),maximum_bytes=4*1024**3)
        intended_k=k[sp,so:so+1].detach().clone();intended_v=v[sp,so:so+1].detach().clone()
        require(exact(intended_k,arguments['key'].reshape(-1,*k.shape[-2:])[-1:]) and
                exact(intended_v,arguments['value'].reshape(-1,*v.shape[-2:])[-1:]),'ROW40_NATIVE_WRITER_KV_MAPPING_MISMATCH')
        self.sequence+=1
        event=dict(site=name,request_id=self.current_request,sequence=self.sequence,observed=1,eligible=1,attempted=1,applied=0,changed=0,changed_elements=0,consumed=0,restored=0,failed=0,regions=[],slot_mapping=p['slots'],source_slot=source,destination_slot=destination,mode=self.mode,
            source_old_nonfinite={kind:int((~torch.isfinite(p['old_'+kind])).sum().item()) for kind in ['key','value']},
            intended_nonfinite=dict(key=int((~torch.isfinite(intended_k)).sum().item()),value=int((~torch.isfinite(intended_v)).sum().item())))
        self.call_events.append(event)
        try:
            for kind,cache,old,intended in [('key',k,p['old_key'],intended_k),('value',v,p['old_value'],intended_v)]:
                for role,page,offset,replacement in [('source',sp,so,old),('destination',dp,do,intended)]:
                    region=cache[page,offset:offset+1];before=fingerprint(region)
                    key=name+'|'+str(self.sequence)+'|'+kind+'|'+role
                    self.regions.write_after_producer(key,region,replacement,page=[0,page//p['factor']])
                    entry=self.regions.entries[key];entry.update(kernel_page=page,start=offset,end=offset+1,cache_kind=kind,cache=cache,call=event,before_sha256=before)
                    entry['event'].update(before_sha256=before,after_sha256=fingerprint(region),expected_sha256=fingerprint(replacement),role=role,cache_kind=kind,byte_exact=exact(region,replacement))
                    require(entry['event']['byte_exact'],'ROW40_REDIRECTION_BYTES_MISMATCH')
                    event['regions'].append(key);event['changed_elements']+=entry['event']['changed_elements']
            event.update(applied=1,changed=int(event['changed_elements']>0),non_target_byte_audit=audit.finish(),total_reserved_bytes=audit.total_reserved)
            event['non_target_exact']=True
            self.peak_bytes=max(self.peak_bytes,sum(e['tensor'].numel()*e['tensor'].element_size() for e in self.regions.entries.values()))
        except BaseException:event['failed']=1;raise

    def before_free(self):
        result=super().before_free()
        for event in self.call_events:
            if event['request_id']==self.current_request and not event['applied']:event['restored']=0
        self.histories={k:v for k,v in self.histories.items() if k[0]!=self.current_request}
        return result
