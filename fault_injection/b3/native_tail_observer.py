"""Observe original KVTail and Native leases against actual writer/reader frames."""
from torch.utils._python_dispatch import _disable_current_modes,TorchDispatchMode
from .foundation_binding import require
from .native import KVTail,factory
from .native_lease_observer import NativeLeaseCalls
from .native_tail_fragment import region
from .native_region_probe import digest,private_roundtrip


class ActualTailReader(TorchDispatchMode):
    """Observe once inside the original KVTail call, before its restoration."""
    def __init__(self,o,entry,impl,schema):super().__init__();self.o,self.entry,self.impl,self.schema=o,entry,impl,schema
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if str(func._schema)!=self.schema:return func(*args,**kwargs)
        before=None;inputs=None
        try:
            with _disable_current_modes():
                value,_=region(self.impl.value_cache,self.entry['reference']['slot'],self.entry['mapping'])
                before=digest(value)
                values={f.name:v for f,v in zip(func._schema.arguments,args)};values.update(kwargs)
                inputs={n:self.o.values(values.get(n)) for n in ('query','key','value','block_table')}
        except Exception as error:self.o.capture_error('NATIVE41_READER:'+str(error))
        result=func(*args,**kwargs)
        try:
            self.o.append(dict(kind='native41_reader',frame=self.o.local.frame,site=self.entry['site'],
                reader_call=self.entry['reader_call'],schema=self.schema,inputs=inputs,
                written_sha256=before,outputs=self.o.values(result)))
        except Exception as error:self.o.capture_error('NATIVE41_READER:'+str(error))
        return result


class TailCalls:
    def __init__(self,o,r,*,baseline):
        from fault_injection.engines.native_regions import NativeRegions
        self.o,self.r,self.baseline=o,r,baseline
        self.leases=NativeLeaseCalls(o,r,NativeRegions);self.pending={};self.probed=set()

    def on_event(self,event):
        if event['kind']!='kv_backend_begin' or event['boundary']!='reader' or not self.baseline:return
        m=event['mapping'];site=event['site']
        if m['token_count']!=1 or m['token_start']<=0 or site in self.probed:return
        try:
            matches=[p for p in self.o.calls.pending.values() if p['call']==event['call']]
            require(len(matches)==1,'NATIVE41_ACTUAL_READER_OBJECT')
            with _disable_current_modes():
                value,proof=region(matches[0]['caches'][1],m['slots'][0],m)
                self.private_native=factory(self.r.native_config,'contract-private-'+self.r.boot_id,1)
                probe=private_roundtrip(value,self.private_native);self.private_native=None
            self.o.append(dict(kind='native41_private',frame=event['frame'],site=site,reader_call=event['call'],
                reference=proof,target=self.o.values(value),private_probe=probe))
            self.probed.add(site)
        except Exception as error:self.o.capture_error('NATIVE41:'+str(error))

    def profile(self,frame,event,arg):
        self.leases.profile(frame,event,arg)
        if frame.f_code is not KVTail.__torch_dispatch__.__code__ or event not in ('call','return'):return
        v=frame.f_locals;mode=v.get('self');func=v.get('func');o=self.o;r=self.r
        if mode.r is not r or func._schema.name.split('::')[-1] not in ('npu_fused_infer_attention_score','npu_fused_infer_attention_score_v2'):return
        try:
            if event=='call':
                source=r.native_kv_writes.get(mode.site)
                if source is None:return
                require(not self.baseline and r.recipe['kind']=='native_kv','NATIVE41_FAULT_SCOPE')
                begins=[e for e in o.events if e['kind']=='kv_backend_begin' and e['call']==o.active_boundaries[-1]]
                require(len(begins)==1 and begins[0]['boundary']=='reader' and begins[0]['site']==mode.site,'NATIVE41_READER_JOIN')
                b=begins[0]
                with _disable_current_modes():
                    require(bool(source['valid'].item()),'NATIVE41_PRODUCT_WRITER_PROOF')
                    value,proof=region(mode.impl.value_cache,source['slot'],b['mapping'])
                entry=dict(start=len(o.events),site=mode.site,reader_call=b['call'],mapping=b['mapping'],reference=proof,target=o.values(value))
                entry['reader_mode']=ActualTailReader(o,entry,mode.impl,str(func._schema))
                entry['reader_mode'].__enter__();self.pending[id(frame)]=entry
            elif id(frame) in self.pending:
                entry=self.pending.pop(id(frame));entry['reader_mode'].__exit__(None,None,None);events=o.events[entry['start']:]
                ops=[e for e in events if e['kind']=='native41_reader' and e['schema']==str(func._schema) and e['reader_call']==entry['reader_call']]
                leases=[e for e in events if e['kind']=='native_lease']
                require(len(ops)==1 and leases and not self.leases.leases and arg is v['result'],'NATIVE41_ACTUAL_READER_RETURN')
                require(digest(v['saved'])==digest(v['region'])==entry['reference']['original_sha256'],'NATIVE41_RESTORED_NEW_V')
                o.append(dict(kind='native41_fault',frame=o.local.frame,site=mode.site,
                    reader_call=entry['reader_call'],reference=entry['reference'],target=entry['target'],
                    reader_sequence=ops[0]['sequence'],lease_sequences=[e['sequence'] for e in leases],
                    restored_sha256=digest(v['region'])))
        except Exception as error:
            pending=self.pending.pop(id(frame),None)
            if pending is not None:pending['reader_mode'].__exit__(None,None,None)
            o.capture_error('NATIVE41:'+str(error))

    def close(self):
        self.leases.close_frame()
        if self.pending:self.o.capture_error('NATIVE41_INCOMPLETE_FRAME')
        for pending in reversed(list(self.pending.values())):pending['reader_mode'].__exit__(None,None,None)
        self.pending.clear()
