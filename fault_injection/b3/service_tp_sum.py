"""Dedicated TP SUM at a reviewed output projection.

The group decides on every business step. No replay on a missing ballot,
an uncertain transport return, or a missing consumer. A successful torch
receipt is evidence at the framework boundary only.
"""
from hashlib import sha256
import inspect
import json
import threading

import torch.distributed as dist

from .quant_squeeze_join import local_spans
from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import SqueezeV2, require, _hash
from .service_tp_operand import decide
from .service_tp_receipt import SumReceipt, verify
from .service_tp_site import local_objects, transport


def active_map(frame, rows):
    spans = local_spans(*frame, rows)
    valid = sum(s.stop-s.start for s in spans)
    require(0 < valid == spans[-1].stop <= rows, 'TP_VALID_PREFIX')
    payload = [(s.sequence,s.start,s.stop) for s in spans]
    return sha256(json.dumps(payload,separators=(',',':')).encode()).hexdigest(), len(spans), valid


class TPSum:
    def __init__(self, runner, module, ops, spec, *, measure=False, site=None, watch=None):
        from vllm.distributed.parallel_state import get_tp_group
        require(not measure and spec.mode=='local_int8_sum' and spec.gain==8, 'TP_PROTOCOL')
        self._init_schedule(runner, module, ops, spec, measure)
        self.q4 = self.model == 'q4'
        if self.q4 and site is None:
            from .service_qsa_input import declared_path
            site=declared_path(spec.role,None)
        self.site_path = site
        self.objects = local_objects(runner, self.q4, site) if site else local_objects(runner,self.q4)
        _, self.layer, self.projector, linear, self.reader = self.objects
        self.tp = get_tp_group()
        self.comm = self.tp.device_communicator
        self.route = transport(self.tp)
        self.wire = None
        self.ident = (tuple(self.tp.ranks), self.tp.rank_in_group, self.tp.unique_name)
        self.cpu, self.device = self.tp.cpu_group, self.tp.device_group
        self.dist = dist.all_reduce
        self.watch = SumReceipt(self.dist) if watch is None else watch
        self.original = self.operands(module)
        self.operation = None
        self.projecting = self.linear = False
        self.seen = self.failed_step = False
        self.sums = self.intact = self.changed_elements = self.refusals = 0
        self.trace_sum = sha256()
        self.receipts = []
        require(module is linear and self.same_binding(), 'TP_OWNER')

    @classmethod
    def operands(cls, module):
        return dict(input_width=module.input_size_per_partition, output_width=module.output_size,
                    linear=type(module).__qualname__, quantization=type(module.quant_method).__qualname__,
                    gather=False, reduce=module.reduce_results, parallel=module.input_is_parallel)

    def same_binding(self):
        from vllm.distributed.parallel_state import get_tp_group
        objs = (local_objects(self.runner,self.q4,self.site_path) if self.site_path
                else local_objects(self.runner,self.q4))
        return (objs[0]==self.objects[0] and all(a is b for a,b in zip(objs[1:],self.objects[1:]))
                and get_tp_group() is self.tp and self.tp.device_communicator is self.comm
                and self.ident==(tuple(self.tp.ranks),self.tp.rank_in_group,self.tp.unique_name)
                and self.cpu is self.tp.cpu_group and self.device is self.tp.device_group
                and self.device is self.comm.device_group
                and (self.wire.reduce_entry if self.wire else self.dist) is dist.all_reduce
                and getattr(self.comm,'quantized_ar',None) is (self.route[0] if self.route else None)
                and self.module.custom_op is None and self.module.bias is None
                and self.original==self.operands(self.module))

    def bound(self):
        ready = self.wire is not None if self.route else self.watch.bound()
        return self.same_binding() and ready and bool(self.operation)

    def active(self):
        return self.thread==threading.get_ident() and self.projecting and self.linear

    def start_transport(self,owner):
        if self.route:
            from .bindings.a5_comm import Wire
            self.wire=Wire(owner,self.tp,self.route)
        else:
            self.watch.start()

    def attach(self):
        require(not self.pins and not self.steps and self.operation and self.same_binding(), 'TP_ATTACH')
        try:
            self.start_transport(self)
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs' if self.q4 else '_prepare_inputs',self.prepare)
            self._bind(self.projector,'forward' if self.q4 else '_forward_o_proj',self.projection)
            self._bind(self.module,'forward',self.line)
            self._bind(self.comm,'all_reduce',self.collective)
            self._bind(self.reader,'combine_and_mix' if self.q4 else 'hc_post',self.read)
        except BaseException:
            self.detach()
            raise

    def detach(self):
        require(not self.projecting and not self.linear and self.watch.active is None, 'TP_LIVE')
        super().detach()
        self.watch.stop()
        self.wire=None

    def execute(self,base,scheduler_output,*args,**kwargs):
        def run(*a,**kw):
            self.seen = self.failed_step = False
            out = base(*a,**kw)
            if self.pending is not None:
                self.reject('TP_MISSING_READER')
            return out
        return super().execute(run,scheduler_output,*args,**kwargs)

    def reject(self, error):
        self.pending = None
        self.first_failure = self.first_failure or str(error)[:160]
        if not self.failed_step:
            self.stats.record('FAILED',error=self.first_failure)
            self.failed_step = True

    def projection(self,base,*args,**kwargs):
        if self.thread!=threading.get_ident() or self.projecting:
            return base(*args,**kwargs)
        self.projecting=True
        try:
            out=base(*args,**kwargs)
        finally:
            self.projecting=False
        if self.pending is not None:
            try:
                row=self.pending
                require('linear' in row and _hash(out)==row['received']['sha256']
                        and (out.data_ptr()==row['linear']) is self.q4,'TP_PUBLISH')
                row['published']=out.data_ptr()
            except Exception as exc:
                self.reject(exc)
        return out

    def line(self,base,*args,**kwargs):
        if not self.projecting or self.thread!=threading.get_ident() or self.linear:
            return base(*args,**kwargs)
        self.linear=True
        try:
            out=base(*args,**kwargs)
        finally:
            self.linear=False
        if self.pending is not None:
            try:
                value=out[0] if isinstance(out, tuple) else out
                result=self.pending['received']
                require(result['ptr']==value.data_ptr() and _hash(value)==result['sha256'],
                        'TP_LINEAR_RETURN')
                self.pending['linear']=value.data_ptr()
            except Exception as exc:
                self.reject(exc)
        return out

    def row_mapping(self,rows):
        request,count,valid = active_map(self.frame,rows)
        options = dict(valid_rows=valid) if self.watch.probe is None else {}
        return request,count,options

    def committed_reader(self,row):
        if self.watch.probe is not None:
            return row['changed']
        sample = row['source_sample']
        self.padding += sample['padding']
        return sample['valid_changed']

    def collective(self,base,input_,*args,**kwargs):
        if self.thread!=threading.get_ident() or not self.linear or not self.projecting:
            return base(input_,*args,**kwargs)
        rows = input_.shape[0] if input_.ndim==2 else 0
        width = self.original['output_width']
        eligible = False
        request = 'unproven'
        count = 0
        options = {}
        try:
            request,count,options = self.row_mapping(rows)
            eligible = (not args and not kwargs and not self.seen and not self.first_failure
                        and self.bound())
        except Exception as exc:
            self.reject(exc)
        self.seen = True
        if self.wire:
            return self.quantized(base,input_,args,kwargs,eligible,request,count,width,
                                  options.get('valid_rows',rows))
        # A lost or conflicting generation is indeterminate. Never replace its
        # missing peer with an unchanged local call or reissue the original SUM.
        capture = self.watch.probe.source if self.watch.probe is not None and len(self.receipts)<32 else None
        item,reason = decide(input_,self.tp,self.operation+request,max(self.steps,1),rows,width,
                             eligible,capture=capture,**options)
        if item is None:
            self.refusals += 1
            self.reject(reason)
            return base(input_,*args,**kwargs)
        out,state = self.watch.invoke(base,item.tensor,self.device,*args,**kwargs)
        try:
            send,received=verify(state,item,out)
            require(_hash(out)==received['sha256'], 'TP_SUM_RETURN')
            self.sums += 1
            item.verify_source(input_)
            self.intact += 1
            self.pending=dict(step=self.steps,request=request,members=count,source=item.original_sha256,
                              rows=rows,scale_bits=item.step_fp32,changed=item.changed,
                              send=send,received=received,source_unchanged=True)
            if item.source_sample is not None:
                self.pending['source_sample']=item.source_sample
        except Exception as exc:
            self.reject(exc)
        return out

    def quantized(self,base,x,args,kwargs,eligible,request,count,width,valid):
        """Vote on the native route, then consume exactly one transport return."""
        import torch
        from .bindings.guards import consensus
        from .service_tp_operand import prepare
        wire=self.wire
        fallback=None
        source=None
        def decide_route():
            nonlocal fallback,source
            require(eligible and x.ndim==2 and x.size(1)==width and 0<valid<=len(x)
                    and x.dtype==torch.bfloat16 and torch.isfinite(x).all(),'TP_SEND_LAYOUT')
            source=_hash(x)
            if wire.engine._skip_reason(x) is not None:
                fallback=prepare(x,len(x),width,valid_rows=valid)
            return (self.operation,self.steps,request,count,tuple(x.shape),valid,
                    'local_absmax' if fallback else wire.kind)
        try:
            consensus(self.tp,decide_route,'TP_SUM_LAYOUT')
        except Exception as exc:
            self.refusals+=1
            self.reject(exc)
            return base(x,*args,**kwargs)
        out=base(fallback.tensor) if fallback else wire.transmit(base,x,valid)
        try:
            if fallback:
                send=dict(branch='local_absmax',stage='ordinary_fallback',sha256=fallback.send_sha256)
                changed,sample,bits=fallback.changed,fallback.source_sample,fallback.step_fp32
            else:
                require(wire.sent is not None,'A5_TP_UNCONSUMED')
                send,changed,bits=wire.message,wire.changed,None
                sample=dict(valid=valid,padding=len(x)-valid,valid_changed=wire.valid_changed,
                            padding_changed=changed-wire.valid_changed)
            require(_hash(x)==source and out.shape==x.shape and out.dtype==x.dtype,'TP_SUM_RETURN')
            received=dict(ptr=out.data_ptr(),sha256=_hash(out),shape=list(out.shape))
            self.sums+=1
            self.intact+=1
            self.pending=dict(step=self.steps,request=request,members=count,source=source,
                              rows=len(x),scale_bits=bits,changed=changed,source_sample=sample,
                              send=send,received=received,source_unchanged=True)
        except Exception as exc:
            self.reject(exc)
        return out

    def read(self,base,*args,**kwargs):
        if self.thread!=threading.get_ident() or self.pending is None or 'published' not in self.pending:
            return base(*args,**kwargs)
        row,self.pending=self.pending,None
        try:
            values=inspect.signature(base).bind(*args,**kwargs).arguments
            value=values['prev_block_output' if self.q4 else 'x']
            require(value.data_ptr()==row['published'] and _hash(value)==row['received']['sha256']
                    and list(value.shape)==row['received']['shape'], 'TP_READER_INPUT')
            row['reader']=value.data_ptr()
        except Exception as exc:
            self.reject(exc)
        out=base(*args,**kwargs)
        if not self.failed_step:
            if out is None:
                self.reject('TP_READER_RETURN')
                return out
            self.completed+=1
            self.batches[row['members']]+=1
            self.changed_elements+=row['changed']
            changed = self.committed_reader(row)
            self.stats.record('CHANGED' if changed else 'UNCHANGED',step=self.steps)
            self.trace.update(row['request'].encode())
            self.trace_sum.update(row['received']['sha256'].encode())
            if len(self.receipts)<32:
                self.receipts.append(row)
        return out

    def report(self):
        report=super().report()
        report.update(role=self.spec.role.key,reader=self.spec.role.reader(self.model),
                      group=list(self.ident[0]),group_name=self.ident[2],rank_index=self.ident[1],
                      sums=self.sums,unchanged_sources=self.intact,changed_elements=self.changed_elements,
                      refusals=self.refusals,receipts=list(self.receipts),digest=self.trace_sum.hexdigest(),
                      native_proven=False,monitor_active=self.watch.slot is not None)
        report['idle'] &= (self.watch.slot is None and self.watch.active is None
                           and not self.projecting and not self.linear)
        if self.watch.probe is not None:
            report['tp_profile'] = dict(self.watch.probe.record)
            report['idle'] &= self.watch.probe.profiler is None
        return report


class Q4Sum(TPSum,SqueezeV2):
    model='q4'


class V41Sum(TPSum,SqueezeV1):
    model='v41'
