"""Observe inside actual attention methods, including opaque outer operators.

No method is replaced and no operator is replayed. This observer is not wired
to admission until the backend identity and producer/reader joins are reviewed.
"""
import contextlib
import copy
import sys
import torch
from torch.utils._python_dispatch import _disable_current_modes, TorchDispatchMode
from .contract_observer import ReadonlyObserver,ObserveMode,request_rows
from .foundation_binding import require
from .kv_slot_contract import slot_map
from .sampling_contract_observer import digest


class KVOptions(TorchDispatchMode):
    def __init__(self,observer):
        super().__init__();self.o=observer

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};o=self.o
        if str(func._schema) not in o.schemas:return func(*args,**kwargs)
        values={f.name:v for f,v in zip(func._schema.arguments,args)}
        row=dict(metadata={},observed=0)
        try:
            require(not set(values)&set(kwargs),'KV_OPTIONS_DUPLICATE_ARGUMENT')
            values.update(kwargs);options={};sources={}
            for field in func._schema.arguments:
                supplied=field.name in values
                require(supplied or field.has_default_value(),'KV_OPTIONS_REQUIRED_ARGUMENT')
                value=values[field.name] if supplied else field.default_value
                sources[field.name]='provided' if supplied else 'omitted_schema_default'
                if 'Tensor' in str(field.type):continue
                if isinstance(value,torch.dtype):value=str(value)
                require(value is None or type(value) in (str,int,float,bool,list,tuple),'KV_OPTIONS_UNREVIEWED_TYPE')
                if type(value) in (list,tuple):
                    require(all(type(x) in (str,int,float,bool) for x in value),'KV_OPTIONS_UNREVIEWED_LIST')
                    value=list(value)
                options[field.name]=value
            row['metadata']=dict(actual_options=options,actual_option_sources=sources,actual_options_complete=True)
        except Exception as error:o.capture_error('KV_OPTIONS:'+str(error))
        o.option_stack.append(row)
        try:return func(*args,**kwargs)
        finally:
            if o.option_stack.pop() is not row or row['observed']!=1:o.capture_error('KV_OPTIONS_JOIN')


class BackendCalls:
    def __init__(self,observer,runtime,methods):
        self.o,self.runtime=observer,runtime;self.codes={};self.pending={};self.order=[]
        for site,obj,kind,fn in methods:
            require(kind in ('writer','reader') and fn.__self__ is obj,'KV_BACKEND_BOUND_METHOD')
            code=fn.__func__.__code__;entries=self.codes.setdefault(code,{})
            require(id(obj) not in entries,'KV_BACKEND_DUPLICATE_BOUNDARY')
            entries[id(obj)]=(site,obj,kind)
        self.callback=self.profile

    def start(self,frame,entry):
        o=self.o;site,obj,kind=entry;values=frame.f_locals
        require(values.get('self') is obj and o.local.depth>0,'KV_BACKEND_RECEIVER')
        ids=self.runtime.request_ids
        require(len(ids)==1 and ids[0] in self.runtime.kv_notices,'KV_BACKEND_SINGLE_LIVE_TICKET')
        notice=copy.deepcopy(self.runtime.kv_notices[ids[0]])
        metadata=values.get('attn_metadata')
        require(metadata is not None,'KV_BACKEND_METADATA_REQUIRED')
        key_cache,value_cache=obj.key_cache,obj.value_cache
        if key_cache is None:
            caches=values['kv_cache'];require(len(caches)==2,'KV_BACKEND_TWO_CACHES_REQUIRED')
            key_cache,value_cache=caches
        require(key_cache.shape==value_cache.shape and key_cache.dtype==value_cache.dtype==torch.bfloat16
            and key_cache.is_contiguous() and value_cache.is_contiguous(),'KV_BACKEND_CACHE_LAYOUT')
        with _disable_current_modes():
            count=metadata.num_actual_tokens
            require(type(count) is int and count==notice['token_count'],'KV_BACKEND_ACTUAL_TOKENS')
            actual_slots=metadata.slot_mapping[:count]
            slots=actual_slots.detach().cpu().tolist()
            table=metadata.block_tables.detach().cpu().tolist()
            lengths=metadata.seq_lens.detach().cpu().tolist()
            require(len(table)==len(lengths)==1,'KV_BACKEND_SINGLE_REQUEST_METADATA')
            tables=getattr(getattr(o.runner,'input_batch',None),'block_table',None)
            actual_table=None if tables is None else tables[notice['group_id']]
            table_layout={n:getattr(actual_table,n,None) for n in
                ('physical_block_size','logical_block_size','blocks_per_phys_block','block_size','use_hybrid_blocks','dcp_world_size','dcp_rank')}
            mapping=slot_map(notice,site,list(key_cache.shape),slots,table[0],lengths[0])
            expected=None
            if kind=='writer':
                expected=[values[n][:count].detach().cpu().reshape(count,*key_cache.shape[-2:]).clone() for n in ('key','value')]
        call=o.next_id();context=contextlib.ExitStack()
        # The original Runtime may deliberately disable outer modes inside its
        # consumer. Enter here, after that boundary, not around execute_model.
        # Preserve the product's existing Consumption/Native modes. Snapshot
        # reads are separately disabled; the real operation keeps its modes.
        context.enter_context(ObserveMode(o));context.enter_context(KVOptions(o))
        self.pending[id(frame)]=dict(site=site,kind=kind,call=call,context=context,caches=(key_cache,value_cache),
            slots=slots,expected=expected)
        if kind=='writer' and o.misdirect_baseline:
            from .kv_misdirect_observer import baseline_start
            self.pending[id(frame)]['misdirect_baseline']=baseline_start(mapping,(key_cache,value_cache))
        if kind=='writer' and o.pre_rope is not None:o.pre_rope.writer_start(site,values['key'],call)
        self.order.append(id(frame));o.active_boundaries.append(call)
        o.append(dict(kind='kv_backend_begin',frame=o.local.frame,call=call,site=site,boundary=kind,
            rows=request_rows(o.runner),
            geometry={n:getattr(obj,n,None) for n in ('num_heads','num_kv_heads','head_size','scale')},
            metadata={n:copy.deepcopy(getattr(metadata,n,None)) for n in ('num_actual_tokens','actual_seq_lengths_q','seq_lens_list','causal')},
            mask=o.values(getattr(metadata,'attn_mask',None)),
            mapping=mapping,notice=notice,block_table_layout=table_layout,
            caches=[o.values(t) for t in (key_cache,value_cache)],
            # Register the existing metadata owner before its temporary view.
            # The observer keeps weak witnesses only: a view that dies when
            # this callback returns must not look like a freed allocation.
            slot_source_tensor=o.values(metadata.slot_mapping),
            slot_tensor=o.values(actual_slots),block_table_tensor=o.values(metadata.block_tables),
            slot_values=slots,block_table_values=table,sequence_lengths=lengths,
            inputs={n:o.values(values.get(n)) for n in ('query','key','value','output')},
            expected_writer_sha256=None if expected is None else [digest(t) for t in expected]))

    def finish(self,frame,result):
        o=self.o;entry=self.pending[id(frame)]
        try:
            require(self.order[-1]==id(frame) and o.active_boundaries[-1]==entry['call'],'KV_BACKEND_NESTING_CHANGED')
            written=None
            if entry['kind']=='writer':
                with _disable_current_modes():
                    index=torch.tensor(entry['slots'],dtype=torch.int64,device=entry['caches'][0].device)
                    actual=[t.view(-1,*t.shape[-2:]).index_select(0,index).cpu() for t in entry['caches']]
                    written=[digest(t) for t in actual]
                    require(written==[digest(t) for t in entry['expected']],'KV_BACKEND_WRITER_BYTES_DIFFER')
            baseline=None
            if 'misdirect_baseline' in entry:
                from .kv_misdirect_observer import baseline_finish
                baseline=baseline_finish(entry['misdirect_baseline'],entry['caches'],entry['expected'])
            o.append(dict(kind='kv_backend_end',frame=o.local.frame,call=entry['call'],site=entry['site'],
                boundary=entry['kind'],outputs=o.values(result),written_sha256=written,misdirect_baseline=baseline))
        finally:
            entry['context'].close();self.pending.pop(id(frame));self.order.pop();o.active_boundaries.pop()

    def profile(self,frame,event,arg):
        extra=getattr(self.o,'native_tail',None)
        if extra is not None:extra.profile(frame,event,arg)
        if self.o.pre_rope is not None:self.o.pre_rope.profile(frame,event,arg)
        if self.o.misdirect is not None:self.o.misdirect.profile(frame,event,arg)
        entries=self.codes.get(frame.f_code)
        if entries is None or event not in ('call','return'):return
        entry=entries.get(id(frame.f_locals.get('self')))
        if entry is None:return
        try:
            if event=='call':self.start(frame,entry)
            elif id(frame) in self.pending:self.finish(frame,arg)
        except Exception as error:self.o.capture_error('KV_BACKEND:'+str(error))

    @contextlib.contextmanager
    def scope(self):
        require(sys.getprofile() is None,'KV_BACKEND_FOREIGN_PROFILER');sys.setprofile(self.callback)
        try:yield
        finally:
            if sys.getprofile() is self.callback:sys.setprofile(None)
            else:self.o.capture_error('KV_BACKEND_PROFILER_REPLACED')
            if self.pending:self.o.capture_error('KV_BACKEND_INCOMPLETE')
            if self.o.misdirect is not None and self.o.misdirect.pending:
                self.o.capture_error('KV_MISDIRECT_INCOMPLETE');self.o.misdirect.pending.clear()
            for key in reversed(self.order):self.pending[key]['context'].close()
            self.pending.clear();self.order.clear();self.o.active_boundaries.clear()
            if self.o.pre_rope is not None:self.o.pre_rope.close_frame()
            extra=getattr(self.o,'native_tail',None)
            if extra is not None:extra.close()


class KVBackendObserver(ReadonlyObserver):
    def configure(self,runtime,methods,schemas,*,misdirect_baseline=False,pre_rope_parents=None):
        self.schemas=frozenset(schemas);self.option_stack=[];self.active_boundaries=[]
        self.misdirect_baseline=misdirect_baseline
        self.misdirect=None
        self.pre_rope=None
        if pre_rope_parents is not None:
            from .pre_rope_observer import PreRopeCalls
            self.pre_rope=PreRopeCalls(self,runtime,pre_rope_parents,baseline=getattr(runtime,'owner',None) is None)
            self.pre_rope.install_baseline_parents()
        if getattr(runtime,'owner',None) is not None and (getattr(runtime,'recipe',None) or {}).get('handler')=='misdirect':
            from .kv_misdirect_observer import MisdirectCalls
            self.misdirect=MisdirectCalls(self,runtime)
        self.calls=BackendCalls(self,runtime,methods)

    def append(self,event):
        if event['kind']=='kv_backend_end' and event['boundary']=='writer' and self.misdirect is not None:
            self.misdirect.writer_completed(event['site'])
        if event['kind']=='operator' and self.active_boundaries:
            event['kv_boundary']=self.active_boundaries[-1]
            if event['schema'] in self.schemas:
                if self.option_stack:
                    event.update(self.option_stack[-1]['metadata']);self.option_stack[-1]['observed']+=1
                else:self.capture_error('KV_BACKEND_OPTIONS_MISSING')
        super().append(event)
        extra=getattr(self,'native_tail',None)
        if extra is not None:extra.on_event(event)

    @contextlib.contextmanager
    def scope(self,boundary,args,kwargs):
        # Do not install an execute_model-wide ObserveMode: a second mode at
        # the real backend would double-record visible calls. Only the inner
        # actual-method scopes observe operators, leaving product modes intact.
        require(getattr(self.local,'depth',0)==0,'KV_BACKEND_NESTED_MODEL_FRAME')
        self.local.depth=1;self.local.modules=[]
        with self.lock:
            self.active_threads+=1;self.frame_sequence+=1;self.local.frame=self.frame_sequence
        notices=[getattr(x,'num_scheduled_tokens') for x in list(args)+list(kwargs.values())
            if isinstance(getattr(x,'num_scheduled_tokens',None),dict)]
        self.local.scheduled=notices[0] if len(notices)==1 else None
        self.append(dict(kind='frame_begin',frame=self.local.frame,boundary=boundary,rank=self.rank,
            rows=request_rows(self.runner),scheduler_notices=copy.deepcopy(notices)))
        try:
            require(self.active_threads==1,'KV_BACKEND_CONCURRENT_CAPTURE')
            with self.calls.scope():yield
        finally:
            self.append(dict(kind='frame_end',frame=self.local.frame,boundary=boundary,rows=request_rows(self.runner)))
            self.local.depth=0;self.local.modules=[]
            with self.lock:self.active_threads-=1
