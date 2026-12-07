"""Passive observations of the unchanged NativeRegions Python/ABI boundary.

The surrounding model observer must supply the actual consumer association.
This journal alone does not bind a contract or prove numerical consumption.
"""
import threading
from .foundation_binding import require
from .native_region_probe import digest
from .environment import fingerprint


class NativeLeaseCalls:
    def __init__(self,observer,runtime,region_class):
        self.o,self.r=observer,runtime
        self.codes={getattr(region_class,n).__code__:n for n in ('acquire','copy','apply','consumed','restore')}
        require(len(self.codes)==5,'NATIVE_DISTINCT_METHODS')
        self.pending={};self.leases={}

    def snapshot(self,row):
        t=row['tensor']
        return dict(tensor=self.o.values(t),sha256=digest(t),version=row['version'],
            stream=int(row['stream'].npu_stream),handle=row['handle'],applied=row['applied'],consumed=row['consumed'])

    def profile(self,frame,event,arg):
        method=self.codes.get(frame.f_code)
        if method is None or event not in ('call','return'):return
        values=frame.f_locals;native=values.get('self')
        if native is not self.r.native:return
        try:
            require(self.o.local.depth>0 and self.r.in_step and self.r.owner is not None,'NATIVE_LEASE_OUTSIDE_MODEL_STEP')
            require(native.owner_text==self.r.owner and native.generation==self.r.generation
                and native.thread==threading.get_ident(),'NATIVE_LEASE_OWNER_THREAD_GENERATION')
            if event=='call':
                call=dict(method=method,frame=self.o.local.frame,runtime_sequence=self.r.sequence,
                    owner=self.r.owner,generation=self.r.generation,requests=list(self.r.request_ids))
                if method=='acquire':
                    call.update(before=digest(values['tensor']),tensor=self.o.values(values['tensor']))
                else:
                    token=values['target'] if method=='copy' else values['token']
                    require(token in self.leases and token in native.active,'NATIVE_LEASE_UNOBSERVED_ACQUIRE')
                    call.update(token=token,before=self.snapshot(native.active[token]))
                    if method=='copy':
                        source=values['source'];require(source in self.leases and source in native.active,'NATIVE_COPY_SOURCE_LEASE')
                        call.update(source=source,source_before=self.snapshot(native.active[source]))
                    if method=='apply':call.update(mode=values['mode'],indices=list(values['indices']))
                    if method=='consumed':
                        require(call['before']['applied'] and not call['before']['consumed'],'NATIVE_LEASE_CONSUMPTION_ORDER')
                        require(call['before']['sha256']==self.leases[token]['written_sha256'],
                            'NATIVE_LEASE_INTERVENING_BYTES_BEFORE_RESTORE')
                self.pending[id(frame)]=call
            else:
                call=self.pending.pop(id(frame));method=call['method']
                if method=='acquire':
                    require(type(arg) is int and arg not in self.leases and arg in native.active,'NATIVE_ACQUIRE_RECEIPT')
                    row=native.active[arg];after=self.snapshot(row)
                    require(after['sha256']==call['before'] and not after['applied'] and not after['consumed'],'NATIVE_ACQUIRE_MUTATED')
                    call.update(token=arg,after=after)
                    self.leases[arg]=dict(original=after['sha256'],written_sha256=None)
                elif method in ('copy','apply'):
                    row=native.active[call['token']];after=self.snapshot(row)
                    require(after['applied'] and not after['consumed'],'NATIVE_SUBMIT_RECEIPT')
                    if method=='copy':require(after['sha256']==call['source_before']['sha256'],'NATIVE_COPY_ACTUAL_BYTES')
                    call.update(after=after,changed=arg)
                    self.leases[call['token']]['written_sha256']=after['sha256']
                elif method=='consumed':
                    after=self.snapshot(native.active[call['token']])
                    require(after['consumed'] and after['sha256']==call['before']['sha256'],'NATIVE_CONSUMER_COMPLETION_BYTES')
                    call.update(after=after)
                else:
                    token=call['token'];require(token not in native.active,'NATIVE_RELEASE_RECEIPT')
                    # restore() retains its real local row after deleting the
                    # lease. Read that actual tensor, never a supplied snapshot.
                    after=self.snapshot(values['row'])
                    require(after['sha256']==self.leases[token]['original'],'NATIVE_RESTORE_ACTUAL_BYTES')
                    require(not call['before']['applied'] or call['before']['consumed'],'NATIVE_RESTORE_BEFORE_CONSUMER')
                    call.update(after=after);del self.leases[token]
                call.update(kind='native_lease',proof_sha256=fingerprint(call))
                self.o.append(call)
        except Exception as error:
            self.pending.pop(id(frame),None);self.o.capture_error('NATIVE_LEASE:'+str(error))

    def close_frame(self):
        if self.pending or self.leases:self.o.capture_error('NATIVE_LEASE:INCOMPLETE_FRAME')
        # Retain the first failure and unresolved identities; do not pretend
        # that a missing restore is fixed by discarding observation state.
