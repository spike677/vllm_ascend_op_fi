"""Observe original KVTail and Native leases against actual writer/reader frames."""
from torch.utils._python_dispatch import _disable_current_modes
from .foundation_binding import require
from .native import KVTail,factory
from .native_lease_observer import NativeLeaseCalls
from .native_tail_fragment import region
from .native_region_probe import digest,private_roundtrip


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
                self.pending[id(frame)]=dict(start=len(o.events),reader_call=b['call'],reference=proof,target=o.values(value))
            elif id(frame) in self.pending:
                entry=self.pending.pop(id(frame));events=o.events[entry['start']:]
                ops=[e for e in events if e['kind']=='operator' and e['schema']==str(func._schema)]
                leases=[e for e in events if e['kind']=='native_lease']
                require(len(ops)==1 and leases and not self.leases.leases and arg is v['result'],'NATIVE41_ACTUAL_READER_RETURN')
                require(digest(v['saved'])==digest(v['region'])==entry['reference']['original_sha256'],'NATIVE41_RESTORED_NEW_V')
                o.append(dict(kind='native41_fault',frame=o.local.frame,site=mode.site,
                    reader_call=entry['reader_call'],reference=entry['reference'],target=entry['target'],
                    reader_sequence=ops[0]['sequence'],lease_sequences=[e['sequence'] for e in leases],
                    restored_sha256=digest(v['region'])))
        except Exception as error:
            self.pending.pop(id(frame),None);o.capture_error('NATIVE41:'+str(error))

    def close(self):
        self.leases.close_frame()
        if self.pending:self.o.capture_error('NATIVE41_INCOMPLETE_FRAME')
        self.pending.clear()
