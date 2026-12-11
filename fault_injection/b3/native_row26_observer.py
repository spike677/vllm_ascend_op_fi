"""Same-frame actual FIA output and norm consumer, plus passive Native leases."""
import copy
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .foundation_binding import require
from .native_row26_fragment import fia,residual,replacement,reader
from .native_region_probe import digest,private_roundtrip
from .native_lease_observer import NativeLeaseCalls
from .row26 import ResidualMode


class Row26Calls:
    def __init__(self,observer,runtime,norms,*,baseline):
        from fault_injection.engines.native_regions import NativeRegions
        self.o,self.r,self.norms,self.baseline=observer,runtime,norms,baseline
        self.leases=NativeLeaseCalls(observer,runtime,NativeRegions)
        from .row26_geometry import live
        self.geometries={site:live(runtime,site) for site in norms}
        self.sources={};self.norm_stack=[];self.pending={};self.probed=set()

    def module_return(self,site,output):pass

    def profile(self,frame,event,arg):
        self.leases.profile(frame,event,arg)
        if frame.f_code is not ResidualMode.__torch_dispatch__.__code__ or event not in ('call','return'):return
        v=frame.f_locals;mode=v.get('self');func=v.get('func')
        if mode.r is not self.r or func._schema.name.split('::')[-1] not in ('npu_add_rms_norm','npu_add_rms_norm_bias'):return
        try:
            require(not self.baseline and len(self.norm_stack)==1 and self.norm_stack[-1]['site']==mode.site,
                'NATIVE26_REAL_NORM_MODE')
            if event=='call':
                self.pending[id(frame)]=dict(start=len(self.o.events),site=mode.site,source=mode.source,residual=mode.residual)
            else:
                begin=self.pending.pop(id(frame));source=self.sources[mode.site]
                require(arg is v['result'] and mode.calls==1 and mode.source['tensor'].data_ptr()==source['tensor'].data_ptr()
                    and mode.source['sequence']==self.r.sequence and mode.source['request_ids']==list(self.r.request_ids)
                    and mode.source['actual_tokens']==source['rows'],'NATIVE26_ACTUAL_PRODUCT_SOURCE')
                with _disable_current_modes():
                    proof=replacement(source['tensor'],mode.residual,v['replacement'],self.geometries[mode.site])
                    consumed=reader(func._schema,v['args'],v.get('kwargs') or {},mode.residual,arg)
                    require(digest(v['saved'])==proof['residual_sha256'],'NATIVE26_RESTORED_SAVED_BYTES')
                events=[e for e in self.o.events[begin['start']:] if e['kind']=='native_lease']
                require(events and not self.leases.leases,'NATIVE26_NATIVE_LEASE_COMPLETION')
                self.o.append(dict(kind='native26_fault',frame=self.o.local.frame,site=mode.site,
                    reference=proof,reader=consumed,lease_sequences=[e['sequence'] for e in events],
                    source_sequence=source['sequence']))
        except Exception as error:
            self.pending.pop(id(frame),None);self.o.capture_error('NATIVE26:'+str(error))

    def operator(self,func,args,kwargs,result):
        name=func._schema.name.split('::')[-1];o=self.o
        if name in ('npu_fused_infer_attention_score','npu_fused_infer_attention_score_v2','npu_add_rms_norm','npu_add_rms_norm_bias'):
            require(not hasattr(o,'native26_schemas') or str(func._schema) in o.native26_schemas,
                'NATIVE26_UNREVIEWED_OPERATOR_SCHEMA')
        if name in ('npu_fused_infer_attention_score','npu_fused_infer_attention_score_v2'):
            require(o.boundaries,'NATIVE26_FIA_ACTUAL_BOUNDARY')
            boundary=o.boundaries[-1]
            begins=[e for e in o.events if e['kind']=='attention_begin' and e['call']==boundary]
            require(len(begins)==1 and begins[0]['boundary']=='compute','NATIVE26_FIA_COMPUTE_JOIN')
            begin=begins[0];site=begin['site'];count=begin['metadata']['num_actual_tokens']
            require(site in self.norms and site not in self.sources,'NATIVE26_REPEATED_FIA')
            with _disable_current_modes():value=fia(result[0],count,self.geometries[site])
            event=dict(kind='native26_fia',frame=o.local.frame,site=site,rows=count,
                boundary=boundary,tensor=o.values(value),sha256=digest(value),requests=list(self.r.request_ids))
            o.append(event);self.sources[site]=dict(event,tensor=value)
        elif name in ('npu_add_rms_norm','npu_add_rms_norm_bias') and self.norm_stack:
            active=self.norm_stack[-1];site=active['site']
            with _disable_current_modes():proof=reader(func._schema,args,kwargs,active['residual'],result)
            o.append(dict(kind='native26_norm_reader',frame=o.local.frame,site=site,reader=proof,
                source_sequence=self.sources[site]['sequence']))
            active['readers']+=1

    def install(self):
        o=self.o
        for site,norm in self.norms.items():
            def before(module,args,kwargs,site=site):
                if not getattr(o.local,'depth',0):return
                try:
                    require(not self.norm_stack and len(args)==2 and not kwargs,'NATIVE26_NORM_ARGUMENTS')
                    source=self.sources[site];require(source['frame']==o.local.frame,'NATIVE26_SOURCE_FRAME')
                    target=args[1]
                    with _disable_current_modes():proof=residual(source['tensor'],target,self.geometries[site])
                    event=dict(kind='native26_norm_before',frame=o.local.frame,site=site,proof=proof,
                        source_sequence=source['sequence'],target=o.values(target))
                    if self.baseline and site not in self.probed:
                        from .native import factory
                        native=factory(self.r.native_config,'contract-private-'+self.r.boot_id,1)
                        # Keep private failures reachable until the window closes.
                        self.private_native=native
                        with _disable_current_modes():event['private_probe']=private_roundtrip(target,native)
                        self.probed.add(site);self.private_native=None
                    o.append(event);self.norm_stack.append(dict(site=site,residual=target,proof=proof,readers=0))
                except Exception as error:o.capture_error('NATIVE26:'+str(error))
            def after(module,args,output,site=site):
                if not getattr(o.local,'depth',0):return
                try:
                    require(self.norm_stack and self.norm_stack[-1]['site']==site,'NATIVE26_NORM_RETURN_JOIN')
                    active=self.norm_stack.pop()
                    require(active['readers']==1 and digest(active['residual'])==active['proof']['residual_sha256'],
                        'NATIVE26_NORM_READ_OR_RESTORE')
                    o.append(dict(kind='native26_norm_after',frame=o.local.frame,site=site,
                        restored_sha256=digest(active['residual']),source_sequence=self.sources[site]['sequence']))
                    del self.sources[site]
                except Exception as error:o.capture_error('NATIVE26:'+str(error))
            o.handles.append(norm.register_forward_pre_hook(before,with_kwargs=True))
            o.handles.append(norm.register_forward_hook(after,always_call=True))

    def close(self):
        self.leases.close_frame()
        if self.sources or self.norm_stack or self.pending:self.o.capture_error('NATIVE26:INCOMPLETE_FRAME')
        self.sources.clear();self.norm_stack.clear();self.pending.clear()
