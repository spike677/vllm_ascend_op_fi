"""Request-owned row14/row40 sites over the existing persistent KV lifecycle."""
import hashlib,inspect,os
from contextlib import nullcontext
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from .kv_base import KVProvider
from fault_injection.engines.kv_quant_loss import slot_intervals,quantize_key
from fault_injection.engines.region_lease import exact
from fault_injection.sites.mla28 import fingerprint,require
from .kv_byte_audit import KVByteAudit


def outside_digest(cache,intervals):
    """Hash every non-target byte, bounded host chunk; no snapshot allocation."""
    flat=cache.reshape(-1);width=cache.shape[-2]*cache.shape[-1];block=cache.shape[1]
    spans=sorted(((p*block+a)*width,(p*block+b)*width) for p,a,b in intervals)
    h=hashlib.sha256();cursor=0
    for start,end in spans+[(flat.numel(),flat.numel())]:
        for offset in range(cursor,start,4*1024*1024):
            raw=flat[offset:min(offset+4*1024*1024,start)].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes();h.update(raw)
        cursor=end
    return h.hexdigest()


from ..model_failure import provider_action,model_step,after_real_result


class Row14Provider(KVProvider):
    def __init__(self,worker,model,worker_identity,*,mechanism,region_kind):
        variants={'external.row14_int8_token_post':('int8','per_token'),
                  'external.row14_int8_head_post':('int8','per_head'),
                  'external.row14_fp8_token_post':('fp8_e4m3','per_token'),
                  'external.row14_fp8_head_post':('fp8_e4m3','per_head')}
        self.allow_saturation=mechanism.endswith('_pre_saturating')
        scale_source='pre_rope' if self.allow_saturation or mechanism.endswith('_pre') else 'post_rope'
        variant=mechanism.removesuffix('_pre_saturating')+'_post' if self.allow_saturation else mechanism[:-4]+'_post' if scale_source=='pre_rope' else mechanism
        require(variant in variants,'ROW14_UNKNOWN_MODE')
        modules=dict(model.named_modules())
        require(all(n in modules and type(getattr(modules[n],'impl',None)).__name__=='AscendAttentionBackendImpl'
                    for n in worker._v2_weight_example_context['census']['full_attention_modules']),'KV_TARGET_LAYER_NOT_FULL_ATTENTION')
        super().__init__(worker,model,worker_identity,mechanism=mechanism,region_kind=region_kind)
        self.format,self.granularity=variants[variant];self.call_events=[];self.sequence=0;self.peak_bytes=0
        self.scale_source=scale_source;self.pre_observer=None
        if scale_source=='pre_rope' or os.environ.get('BLUE_PRE_ROPE_DIAGNOSTIC')=='1':
            from .kv_pre_rope import PreRopeReference
            self.pre_observer=PreRopeReference()

    def before_writer(self,name,impl,arguments):return None

    @provider_action
    def dispatch(self,action,settings,*,owner,generation):
        result=super().dispatch(action,settings,owner=owner,generation=generation)
        if action=='register':self.regions.maximum_bytes=4*1024**3
        return result

    def slots(self,arguments):
        metadata=arguments.get('attn_metadata')
        v=arguments.get('slot_mapping') if metadata is None else metadata.slot_mapping[:metadata.num_actual_tokens]
        require(torch.is_tensor(v) and v.numel()>0,'KV_ACTUAL_SLOTS_REQUIRED')
        return [int(s) for s in v.detach().reshape(-1).cpu().tolist()]

    def owned(self,cache):
        notice=self.owner_observation();table=self.runner.input_batch.block_table.block_tables[0]
        allocation=notice['allocation_block_sizes']['0'];block=cache.shape[1]
        require(table.physical_block_size==allocation and table.block_size==block and allocation%block==0 and table.blocks_per_phys_block==allocation//block and table.dcp_world_size==1,'KV_HYBRID_PAGE_LAYOUT_CHANGED')
        require(all(g==0 for g,p in notice['pages']),'KV_FULL_GROUP_MAPPING_UNREVIEWED')
        factor=table.blocks_per_phys_block
        return {p*factor+j for g,p in notice['pages'] for j in range(factor)},factor

    def after_writer(self,name,impl,arguments):
        cache=impl.key_cache;value_cache=impl.value_cache
        require(cache.ndim==4 and cache.dtype==torch.bfloat16 and cache.is_contiguous(),'ROW14_KEY_CACHE_LAYOUT')
        slots=self.slots(arguments);pages,factor=self.owned(cache)
        intervals=slot_intervals(slots,cache.shape[1],cache.shape[0],pages)
        # Legitimate producer writes to new slots may bump the shared K/V
        # version counter; retained fault bytes must remain exact.
        for key in list(self.regions.entries):
            if key.startswith(name+'|'):self.regions.acknowledge_disjoint_writer(key)
        if getattr(getattr(self,'_model_failure_state',None),'first_failure',None) is not None:
            # The real cache writer already ran. Keep old leases synchronized
            # with proven disjoint writes, but submit no new fault writes.
            return
        self.sequence+=1;event=dict(site=name,request_id=self.current_request,sequence=self.sequence,observed=1,eligible=1,attempted=1,applied=0,changed=0,changed_elements=0,consumed=0,restored=0,failed=0,regions=[],slot_mapping=slots)
        self.call_events.append(event)
        used=sum(e['tensor'].numel()*e['tensor'].element_size() for e in self.regions.entries.values())
        audit=KVByteAudit(cache,value_cache,intervals,[],held_bytes=used,new_bytes=len(slots)*cache.shape[-2]*cache.shape[-1]*cache.element_size(),maximum_bytes=4*1024**3)
        try:
            source=arguments['key'].reshape(-1,*cache.shape[-2:])[:len(slots)]
            pre=None
            if getattr(self,'pre_observer',None) is not None:
                pre,event['pre_rope_reference']=self.pre_observer.take(arguments['key'])
                pre=pre.reshape(-1,*cache.shape[-2:])[:len(slots)]
                if getattr(self,'scale_source','post_rope')=='post_rope':
                    from fault_injection.engines.kv_quant_loss import QuantizationBoundError
                    event['pre_rope_readonly_checks']=[]
                    for fmt in ['int8','fp8_e4m3']:
                        for gran in ['per_token','per_head']:
                            try:
                                unused,metrics=quantize_key(source,format=fmt,granularity=gran,scale_source='pre_rope',pre_rope=pre)
                                event['pre_rope_readonly_checks'].append(dict(status='BOUND_PASSED',**metrics))
                            except QuantizationBoundError as error:
                                event['pre_rope_readonly_checks'].append(dict(status='BOUND_FAILED_NO_WRITE',**error.metrics))
            mapping={s:i for i,s in enumerate(slots)}
            for page,start,end in intervals:
                region=cache[page,start:end]
                expected=source[[mapping[page*cache.shape[1]+j] for j in range(start,end)]]
                require(exact(region,expected),'ROW14_NATIVE_WRITER_KEY_MAPPING_MISMATCH')
                indexes=[mapping[page*cache.shape[1]+j] for j in range(start,end)]
                transformed,metrics=quantize_key(region,format=self.format,granularity=self.granularity,
                    scale_source=getattr(self,'scale_source','post_rope'),pre_rope=pre[indexes] if pre is not None else None,
                    allow_saturation=getattr(self,'allow_saturation',False))
                key=name+'|'+str(self.sequence)+'|K|'+str(page)+':'+str(start)
                before=fingerprint(region)
                self.regions.write_after_producer(key,region,transformed,page=[0,page//factor])
                entry=self.regions.entries[key];entry.update(kernel_page=page,start=start,end=end,cache_kind='key',cache=cache,call=event,before_sha256=before)
                require(exact(region,transformed),'ROW14_CACHE_CPU_REFERENCE_MISMATCH')
                entry['event'].update(metrics,before_sha256=before,after_sha256=fingerprint(region),reference_sha256=fingerprint(transformed),reference_exact=True)
                event['regions'].append(key);event['changed_elements']+=metrics['changed_elements']
            event.update(applied=1,changed=int(event['changed_elements']>0),non_target_byte_audit=audit.finish())
            event['non_target_exact']=True
            used=sum(e['tensor'].numel()*e['tensor'].element_size() for e in self.regions.entries.values());self.peak_bytes=max(self.peak_bytes,used)
            event['total_reserved_bytes']=audit.total_reserved
        except BaseException:event['failed']=1;raise

    def install(self):
        provider=self
        for name,impl in self.sites:
            for method in ('reshape_and_cache','do_kv_cache_update','forward_impl'):
                require(method not in vars(impl),'KV_IMPL_ALREADY_WRAPPED')
                original=getattr(impl,method);signature=inspect.signature(original)
                if method!='forward_impl':
                    def writer(*args,_name=name,_impl=impl,_original=original,_sig=signature,**kwargs):
                        bound=_sig.bind(*args,**kwargs);provider.before_writer(_name,_impl,bound.arguments)
                        result=_original(*args,**kwargs)
                        with after_real_result('kv_writer_post'):
                            provider.after_writer(_name,_impl,bound.arguments)
                        return result
                    wrapper=writer
                else:
                    class Consumer(TorchDispatchMode):
                        def __init__(self,site):super().__init__();self.site=site
                        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                            kwargs=kwargs or {};a={p.name:v for p,v in zip(func._schema.arguments,args)};a.update(kwargs);selected=[]
                            if 'fused_infer_attention_score' in func._schema.name:
                                table=a.get('block_table');seq=a.get('actual_seq_lengths_kv')
                                seq=seq.detach().cpu().tolist() if torch.is_tensor(seq) else seq
                                for key,entry in provider.regions.entries.items():
                                    if not key.startswith(self.site+'|'):continue
                                    values=a.get(entry['cache_kind']);values=values if isinstance(values,(list,tuple)) else [values]
                                    cache=entry['cache']
                                    matched=any(torch.is_tensor(v) and v.data_ptr()==cache.data_ptr() and v.numel()*v.element_size()==cache.numel()*cache.element_size() for v in values)
                                    if not matched:continue
                                    require(torch.is_tensor(table) and table.ndim==2 and table.shape[0]==1 and isinstance(seq,(list,tuple)) and len(seq)==1,'KV_READER_TABLE_OR_LENGTH_UNPROVEN')
                                    pages=table[0].detach().cpu().tolist();positions=[j for j,p in enumerate(pages) if p==entry['kernel_page']]
                                    require(len(positions)==1 and positions[0]*cache.shape[1]+entry['end']<=seq[0],'KV_READER_SLOT_OUTSIDE_SEQUENCE')
                                    lease=provider.regions.leases._get(entry['token']);require(exact(entry['tensor'],lease['expected']),'KV_READER_BYTES_CHANGED')
                                    selected.append((key,entry,positions[0],seq[0]))
                            result=func(*args,**kwargs)
                            with after_real_result('kv_consumer_post'):
                                for key,entry,position,seq_len in selected:
                                    provider.regions.consumed(key)
                                    if not entry.get('reader_proof'):
                                        entry['reader_proof']=dict(operator=func._schema.name,request_id=provider.current_request,kernel_page=entry['kernel_page'],block_table_position=position,start=entry['start'],end=entry['end'],seq_len=seq_len,device_read_completed=True)
                                        provider.readers.append(dict(region=key,**entry['reader_proof']))
                                    call=entry['call'];call['consumed']=int(all(provider.regions.entries[n]['event']['consumed'] for n in call['regions']))
                            return result
                    def consumer(*args,_name=name,_original=original,**kwargs):
                        with Consumer(_name):return _original(*args,**kwargs)
                    wrapper=consumer
                setattr(impl,method,wrapper);self.patches.append((impl,method,wrapper))
        require('execute_model' not in vars(self.runner),'KV_RUNNER_ALREADY_OWNED')
        original=self.runner.execute_model
        def execute(scheduler,*args,**kwargs):
            ids=list(scheduler.num_scheduled_tokens);require(len(ids)<=1,'KV_SERIAL_ONLY')
            if not ids:return original(scheduler,*args,**kwargs)
            self.current_request=ids[0];self.owner_observation();self.inside+=1
            try:
                with model_step(provider),(provider.pre_observer if provider.pre_observer is not None else nullcontext()):
                    result=original(scheduler,*args,**kwargs)
                require(provider.pre_observer is None or not provider.pre_observer.pending,'PRE_ROPE_WRITER_NOT_JOINED')
                return result
            except BaseException as error:self.failure=str(error);raise
            finally:self.inside-=1
        self.runner.execute_model=execute;self.patches.append((self.runner,'execute_model',execute))
        require(not hasattr(self.worker,'_v2_active_kv_provider'),'KV_PROVIDER_ALREADY_ACTIVE');self.worker._v2_active_kv_provider=self

    def before_free(self):
        entries=list(self.regions.entries.values())
        result=super().before_free()
        for e in entries:
            restored=fingerprint(e['tensor']);require(restored==e['before_sha256'],'KV_REGION_RESTORE_SHA_MISMATCH')
            e['event']['restored_sha256']=restored
        for call in self.call_events:
            if call['request_id']==self.current_request:call['restored']=1
        return result

    def query(self,*,owner,generation):
        result=super().query(owner=owner,generation=generation)
        result['region_events']=result['events'];result['events']=self.call_events
        result['coverage']={k:sum(e[k] for e in self.call_events) for k in ('observed','eligible','attempted','applied','changed','consumed','restored','failed')}
        result['peak_backup_bytes']=self.peak_bytes;result['maximum_backup_bytes']=4*1024**3
        return result
