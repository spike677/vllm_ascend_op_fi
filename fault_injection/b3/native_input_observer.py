"""Passive C28 joins on the original norm, quant.apply and Native calls."""
import contextlib
import sys
import torch
from .foundation_binding import require
from .quant import QuantMode
from .quant_contract_observer import QuantObserver
from .native_lease_observer import NativeLeaseCalls
from .native_input_fragment import mapping
from .native_region_probe import digest,private_roundtrip


class NativeInputObserver(QuantObserver):
    @contextlib.contextmanager
    def scope(self,boundary,args,kwargs):
        require(sys.getprofile() is None,'NATIVE20_FOREIGN_PROFILER')
        callback=self.native_calls.profile
        with super().scope(boundary,args,kwargs):
            sys.setprofile(callback)
            try:yield
            finally:
                if sys.getprofile() is callback:sys.setprofile(None)
                else:self.capture_error('NATIVE20_PROFILER_REPLACED')
                self.native_calls.close()


class InputCalls:
    def __init__(self,o,r,schemes,*,baseline):
        from fault_injection.engines.native_regions import NativeRegions
        self.o,self.r,self.baseline=o,r,baseline
        self.leases=NativeLeaseCalls(o,r,NativeRegions)
        self.codes={};self.sources={};self.pending={};self.quant={};self.probed=set()
        for site,module,fn in schemes:
            self.codes.setdefault(fn.__code__,{})[site]=(module,fn)

    def install_norms(self,decoders):
        for name,decoder in decoders.items():
            for norm in (decoder.input_layernorm,decoder.post_attention_layernorm):
                def post(module,args,result,name=name):
                    if not getattr(self.o.local,'depth',0):return
                    try:
                        value=result[1] if isinstance(result,tuple) else args[0]
                        require(isinstance(value,torch.Tensor),'NATIVE20_NORM_SOURCE')
                        event=dict(kind='native20_norm_source',frame=self.o.local.frame,decoder=name,
                            value=self.o.values(value),sha256=digest(value))
                        self.o.append(event);self.sources[name]=dict(event,tensor=value)
                    except Exception as error:self.o.capture_error('NATIVE20:'+str(error))
                self.o.handles.append(norm.register_forward_hook(post))

    def profile(self,frame,event,arg):
        self.leases.profile(frame,event,arg)
        if event not in ('call','return'):return
        v=frame.f_locals;o=self.o;r=self.r
        if frame.f_code in self.codes:
            site=v.get('_site');pair=self.codes[frame.f_code].get(site)
            if pair is None:return
            try:
                require(v.get('layer') is pair[0] and getattr(o.local,'depth',0)>0,'NATIVE20_ACTUAL_APPLY')
                if event=='call':
                    parents=[name for name in self.sources if site.startswith(name+'.')]
                    require(len(parents)==1,'NATIVE20_SAME_DECODER_SOURCE')
                    source=self.sources[parents[0]];x=v['x'];rows=sum(o.local.scheduled.values())
                    require(source['frame']==o.local.frame and len(o.local.scheduled)==1,'NATIVE20_SOURCE_STEP')
                    proof=mapping(source['tensor'],x,rows)
                    require(proof['source_sha256']==source['sha256'],'NATIVE20_SOURCE_CHANGED')
                    if not self.baseline:require(r.native_residuals.get(parents[0]) is source['tensor'],'NATIVE20_PRODUCT_SOURCE_IDENTITY')
                    entry=dict(kind='native20_apply_before',frame=o.local.frame,site=site,
                        source_sequence=source['sequence'],proof=proof,target=o.values(x),requests=list(r.request_ids))
                    if self.baseline and site not in self.probed:
                        from .native import factory
                        self.private_native=factory(r.native_config,'contract-private-'+r.boot_id,1)
                        entry['private_probe']=private_roundtrip(x,self.private_native)
                        self.private_native=None;self.probed.add(site)
                    o.append(entry);self.pending[id(frame)]=dict(entry,tensor=x)
                else:
                    entry=self.pending.pop(id(frame));restored=digest(entry['tensor'])
                    require(restored==entry['proof']['target_sha256'],'NATIVE20_APPLY_RESTORE')
                    o.append(dict(kind='native20_apply_after',frame=o.local.frame,site=site,
                        before_sequence=entry['sequence'],restored_sha256=restored))
            except Exception as error:
                self.pending.pop(id(frame),None);o.capture_error('NATIVE20:'+str(error))
        elif frame.f_code is QuantMode.__torch_dispatch__.__code__:
            mode=v.get('self');func=v.get('func')
            if mode.r is not r or func._schema.name.split('::')[-1]!='npu_dynamic_quant':return
            try:
                require(not self.baseline and r.recipe['handler']=='input_buffer_swap','NATIVE20_FAULT_SCOPE')
                if event=='call':self.quant[id(frame)]=len(o.events)
                else:
                    start=self.quant.pop(id(frame));events=o.events[start:]
                    dqs=[e for e in events if e['kind']=='operator' and e['schema'].split('(')[0].endswith('::npu_dynamic_quant')]
                    leases=[e for e in events if e['kind']=='native_lease']
                    require(len(dqs)==1 and leases and not self.leases.leases and mode.native_applied
                        and digest(v['saved'])==digest(mode.source),'NATIVE20_ACTUAL_DQ_AND_RESTORE')
                    o.append(dict(kind='native20_fault',frame=o.local.frame,site=mode.site,
                        dq_sequence=dqs[0]['sequence'],lease_sequences=[e['sequence'] for e in leases],
                        restored_sha256=digest(mode.source),returned_pair=o.values(arg)))
            except Exception as error:
                self.quant.pop(id(frame),None);o.capture_error('NATIVE20:'+str(error))

    def close(self):
        self.leases.close_frame()
        if self.pending or self.quant:self.o.capture_error('NATIVE20_INCOMPLETE_FRAME')
        self.sources.clear();self.pending.clear();self.quant.clear()
