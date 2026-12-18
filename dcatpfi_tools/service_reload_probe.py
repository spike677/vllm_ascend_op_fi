"""Observe one native reload in a sealed, no-fault Qwen4 A2 rehearsal.

Python 3.12 local monitoring is limited to the reviewed loader functions on
the calling thread. No loader/dispatcher replacement, tensor copies, long-
lived tensor references or device-address logging. Explicit synchronization
changes timing. This is diagnostic evidence, never a recovery verdict.
"""
from collections import Counter,deque
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import get_ident
from time import monotonic
from types import CodeType
from weakref import ref


SOURCES={
    'model_loader.reload.layerwise':'26f64310af2a20855b6842fa7f361039edc61357345effee531ee0077478ef76',
    'model_loader.reload.meta':'5de87f9c425ebfdc37b48a677a919520f15fad0c0c94a1475df6b4caa91770d7',
    'model_loader.weight_utils':'9dca69a8d676516208d6742d5d50ce78b99bfd40630a4afadb8348494e71734a',
    'layers.linear':'086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0',
    'utils':'93c3330a4e24f3518b974922f0d66d45d2f7a8c691deb235c01c84a9a247a1af',
}
W4='vllm_ascend.quantization.methods.w4a8.w4a8'
SLOT=3
NAME='dedicated-native-reload'
MODE='kernel-phases-v2'


def check(ok,why):
    if not ok:
        raise ValueError('RELOAD_TRACE_'+why)


def reviewed():
    check(hasattr(sys,'monitoring') and sys.monitoring.get_tool(SLOT) is None,'TOOL_IN_USE')
    from vllm.model_executor import utils
    from vllm.model_executor.layers import linear
    from vllm.model_executor.model_loader import weight_utils
    from vllm.model_executor.model_loader.reload import layerwise, meta
    modules={'model_loader.reload.layerwise':layerwise, 'model_loader.reload.meta':meta,
             'model_loader.weight_utils':weight_utils, 'layers.linear':linear, 'utils':utils}
    check(SOURCES.keys()==modules.keys(),'REVIEWED_MODULES')
    for key,digest in SOURCES.items():
        obj=modules[key]
        check(sha256(Path(obj.__file__).read_bytes()).hexdigest()==digest,'SOURCE_'+key)
    layers=modules['model_loader.reload.layerwise']
    merged=modules['layers.linear'].MergedColumnParallelLinear
    helper=modules['utils'].copy_weight_
    check(modules['layers.linear'].copy_weight_ is helper and
          layers.materialize_layer is modules['model_loader.reload.meta'].materialize_layer,
          'METHOD_IDENTITY')
    online,=(code for code in layers.make_online_process_loader.__code__.co_consts
             if isinstance(code,CodeType) and code.co_name=='online_process_loader')
    codes=dict(buffer=online,process=layers._layerwise_process.__code__,
               copy=helper.__code__,post=layers._process_loaded_layer.__code__,
               restore=layers._copy_and_restore_kernel_tensors.__code__,
               source=modules['model_loader.weight_utils'].safetensors_weights_iterator.__code__)
    for key,lines in (('buffer',{205,206}),('process',{399,402,409,411}),('copy',{118}),
                      ('post',{446,455}),('restore',{481,482,483,488,490})):
        check(lines<={n for _,_,n in codes[key].co_lines()},'LINES_'+key)
    check(merged.weight_loader.__code__.co_firstlineno==852,'MERGED_COLUMN')
    from fault_injection.b3.service_moe_sources import SOURCES as routed
    import vllm_ascend
    module=sys.modules.get(W4)
    # The image check need not initialize NPU operator extensions on the host.
    path=Path(vllm_ascend.__file__).parent.joinpath(*W4.split('.')[1:]).with_suffix('.py')
    check(sha256(path.read_bytes()).hexdigest()==routed['q4'][W4],'W4_SOURCE')
    if module is not None:
        fn=module.AscendW4A8DynamicFusedMoEMethod.process_weights_after_loading
        check(Path(fn.__code__.co_filename).resolve()==path.resolve()
              and {322,323,324,359}<={n for _,_,n in fn.__code__.co_lines()},'W4_METHOD')
        codes['w4']=fn.__code__
    return codes,merged


def metadata(t):
    """Describe shape, relative view and alignment only. Never dereference payload."""
    import torch
    if not isinstance(t,torch.Tensor):
        return None
    info=dict(device=str(t.device),dtype=str(t.dtype),shape=list(t.shape),stride=list(t.stride()),
              offset=int(t.storage_offset()),bytes=t.element_size()*t.numel(),meta=t.is_meta)
    if not t.is_meta and t.layout==torch.strided:
        info.update(backing_bytes=t.untyped_storage().nbytes(),page_offset=t.data_ptr()%4096)
    return info


def scalar(obj):
    if obj is None or type(obj) in (str,int,bool):
        return obj
    if type(obj) in (tuple,list) and all(type(i) is int for i in obj):
        return list(obj)
    return type(obj).__qualname__


class Probe:
    def __init__(self,file,synchronize,merged,paths):
        self.file,self.sync,self.merged,self.paths=file,synchronize,merged,paths
        self.thread=get_ident()
        self.counts=Counter()
        self.recent=deque(maxlen=24)
        self.sources={}
        self.buffered={}
        self.slot=None
        self.active=None
        self.confirmed=None
        self.started=monotonic()
        self.method_sources={}
        self.with_kernels=False
        self.detailed=False
        self.owner=None
        self.restoring=None

    def send(self,event,**data):
        row=dict(event=event,seq=self.counts['sequence'],t=monotonic()-self.started,**data)
        self.counts['sequence']+=1
        self.file.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
        self.file.flush()
        return row['seq']

    def barrier(self,stage):
        self.send('sync_begin',stage=stage,prior=self.confirmed)
        self.sync()
        self.confirmed=self.send('sync_complete',stage=stage)

    def yielded(self,loc,value):
        self.counts['source_yields']+=1
        if type(value) not in (tuple,list) or len(value)!=2 or type(value[0]) is not str:
            return
        k,t=value
        if not hasattr(t,'shape') or not k.endswith('weight'):
            return
        # Buffer holds the real tensor, not this observer. Only exact identity
        # can associate a yielded key with a later loader call.
        if len(self.sources)>=8192:
            self.sources={key:pair for key,pair in self.sources.items() if pair[0]() is not None}
            if len(self.sources)>=8192:
                self.counts['source_limit']+=1
                return
        file=loc.get('st_file')
        self.sources[id(t)]=(ref(t),dict(ordinal=self.counts['source_yields'],key=k,
                              shard=Path(file).name if isinstance(file,(str,Path)) else None))

    def buffer(self,loc,line):
        layer=loc['layer']
        if not isinstance(layer,self.merged):
            return
        args=loc['bound_args']
        if line==205:
            self.counts['buffered']+=1
            x=args.arguments.get('loaded_weight')
            src=self.sources.pop(id(x),None)
            data=dict(order=self.counts['buffered'],name=loc['param_name'],
                      shard_id=scalar(args.arguments.get('loaded_shard_id')),
                      yielded=src[1] if src and src[0]() is x else None,
                      param=metadata(args.arguments.get('param')),source=metadata(x))
            self.buffered[id(args)]=data
        elif line==206:
            self.buffered[id(args)]['counted_elements']=int(loc['num_loaded'])
            self.counts['counted']+=1

    def fence(self,phase,**extra):
        """Narrow timing only. A returned loader may still have submitted work."""
        item=self.active
        token=self.send('fence_begin',phase=phase,prior=self.confirmed,path=item['path'],
                        order=item['order'],cls=item['cls'],replay=item['replay'],**extra)
        self.sync()
        self.confirmed=self.send('fence_end',token=token)

    def kernel(self,kind,loc,n):
        # Observe the actual processed tensors and their old destinations in
        # the reload implementation. No temporary tensor or module is retained.
        if not self.detailed or self.active is None or id(loc['layer'])!=self.owner:
            return
        if kind=='w4':
            phase={322:'before_nz',323:'w13_nz',324:'w2_nz',359:'w13_packed',0:'w4_return'}.get(n)
            if phase:
                layer=loc['layer']
                fields={k:self.describe(getattr(layer,k)) for k in ('w13_weight','w2_weight')
                        if hasattr(layer,k)}
                self.fence(phase,fields=fields)
            return
        if kind=='post':
            if n==446:
                cls=type(loc['quant_method'])
                recipe=type(getattr(loc['quant_method'],'quant_method',None))
                # Record only the exact installed implementation and its digest.
                methods=[]
                for impl in (cls,recipe):
                    if impl is type(None):
                        continue
                    if impl not in self.method_sources:
                        module=impl.__module__
                        source=getattr(sys.modules.get(module),'__file__',None)
                        self.method_sources[impl]=dict(module=module,name=impl.__qualname__,
                            sha256=sha256(Path(source).read_bytes()).hexdigest() if source else None)
                    methods.append(self.method_sources[impl])
                self.fence('before_quant',methods=methods)
            elif n==455:
                self.fence('after_postprocess')
            return
        if self.restoring is not None:
            self.fence('after_restore_copy',source_event=self.restoring)
            self.restoring=None
        if n in (482,488):
            name=loc['name']
            dst=loc['param' if n==482 else 'buffer']
            src=getattr(loc['layer'],name)
            self.fence('before_restore_copy',name=name,kind='parameter' if n==482 else 'buffer',
                       src=self.describe(src),dst=self.describe(dst))
            self.restoring=self.confirmed
        elif n==490:
            self.fence('before_rebind')

    @staticmethod
    def describe(tensor):
        data=metadata(tensor)
        if data and tensor.device.type=='npu' and not tensor.is_meta:
            from torch_npu import get_npu_format
            data['npu_format']=int(get_npu_format(tensor))
        return data

    def process(self,loc,line):
        if line==399:
            layer=loc['layer']
            self.counts['materializing']+=1
            path=self.paths.get(id(layer))
            self.active=dict(order=self.counts['materializing'],path=path,
                             cls=type(layer).__qualname__,replay=0)
            self.recent.append(self.active)
            self.tracked=isinstance(layer,self.merged)
            self.owner=id(layer)
            self.detailed=self.with_kernels and bool(path) and path.endswith((
                '.linear_attn.in_proj_qkvz','.mlp.experts.routed_experts',
                '.mlp.shared_expert.gate_up_proj'))
            if self.detailed:
                self.fence('before_materialize',buffered=len(loc['info'].loaded_weights),
                           stage_on_cpu=bool(loc['info'].stage_on_cpu))
            if self.tracked:
                info=loc['info']
                self.send('materialize',**self.active,buffered=len(info.loaded_weights),
                          stage_on_cpu=bool(info.stage_on_cpu),
                          topology={k:scalar(getattr(layer,k,None))
                                    for k in ('tp_rank','tp_size','disable_tp','use_sp')})
        elif line==402 and 'materialized' not in self.active:
            self.active['materialized']=True
            if self.tracked:
                self.barrier('materialized')
            elif self.detailed:
                self.fence('after_materialize')
        elif line==409:
            if (self.detailed and not self.tracked and self.active['replay']
                    and self.active['replay']%128==0):
                self.fence('replay_progress',next_parameter=loc['name'])
            self.counts['replay_entered']+=1
            self.active['replay']+=1
            if self.tracked:
                args=loc['args']
                data=self.buffered.pop(id(args),None)
                self.send('replay',**self.active,name=loc['name'],origin=data,
                          actual_param=metadata(loc['param']),
                          shard_id=scalar(args.arguments.get('loaded_shard_id')),
                          source=metadata(args.arguments.get('loaded_weight')))
        elif line==411:
            self.active['processed_inputs']=True
            if self.detailed:
                self.fence('after_replay')

    def copied(self,loc,caller):
        if self.active is None or not self.tracked:
            return
        self.counts['copies_entered']+=1
        self.slot=self.send('copy',**self.active,src=metadata(loc['src']),dst=metadata(loc['dst']),
                            loader=caller.f_code.co_name,line=caller.f_lineno,
                            slice={k:scalar(caller.f_locals.get(k)) for k in
                                   ('output_dim','shard_offset','start_idx','shard_size','loaded_shard_id')})
        self.barrier('before_copy')

    def returned(self,kind):
        if kind=='copy' and self.slot is not None:
            self.send('copy_return',slot=self.slot)
            self.barrier('after_copy')
            self.slot=None
            self.counts['copies_completed']+=1
        if kind=='process' and self.active is not None:
            self.counts['processed']+=1
            self.active['returned']=True
            if self.detailed:
                check(self.restoring is None,'UNCLOSED_RESTORE')
                self.fence('layer_complete')
            self.detailed=False
            self.owner=None
            if self.tracked:
                self.send('layer_return',**self.active)
            self.active=None

    @contextmanager
    def record(self,codes):
        """Register only local events. Never take another tool's slot."""
        monitor=sys.monitoring
        check(monitor.get_tool(SLOT) is None,'TOOL_IN_USE')
        events=monitor.events
        kinds={v:k for k,v in codes.items()}
        basic={'process','buffer','copy','source'}
        self.with_kernels=set(codes)-{'w4'}==basic|{'post','restore'}
        check(len(kinds)==len(codes) and (set(codes)==basic or self.with_kernels),'CODES')
        def line(code,n):
            if get_ident()!=self.thread:
                return
            kind=kinds[code]
            frame=sys._getframe(1)
            if kind=='process' and n in (399,402,409,411):
                self.process(frame.f_locals,n)
            elif kind=='buffer' and n in (205,206):
                self.buffer(frame.f_locals,n)
            elif kind in ('post','restore','w4') and self.detailed:
                self.kernel(kind,frame.f_locals,n)
            elif kind=='copy' and n==118 and self.active is not None:
                self.copied(frame.f_locals,frame.f_back)

        def yielded(code,offset,value):
            if get_ident()==self.thread:
                self.yielded(sys._getframe(1).f_locals,value)

        def returned(code,offset,value):
            if get_ident()==self.thread:
                if kinds[code]=='w4':
                    self.kernel('w4',sys._getframe(1).f_locals,0)
                self.returned(kinds[code])

        callbacks={}
        masks={}
        monitor.use_tool_id(SLOT,NAME)
        try:
            check(not monitor.get_events(SLOT),'GLOBAL_EVENTS')
            for event,fn in ((events.LINE,line),(events.PY_RETURN,returned),(events.PY_YIELD,yielded)):
                callbacks[event]=monitor.register_callback(SLOT,event,fn)
                check(callbacks[event] is None,'CALLBACK')
            for role,code in codes.items():
                masks[code]=monitor.get_local_events(SLOT,code)
                check(not masks[code],'LOCAL_EVENTS')
                mask=events.PY_YIELD if role=='source' else events.LINE
                if role in ('process','copy','w4'):
                    mask|=events.PY_RETURN
                monitor.set_local_events(SLOT,code,mask)
            yield
        finally:
            for code,previous in masks.items():
                monitor.set_local_events(SLOT,code,previous)
            for event,previous in callbacks.items():
                monitor.register_callback(SLOT,event,previous)
            monitor.free_tool_id(SLOT)


@contextmanager
def trace(worker,operation,run):
    """A pre-authorized diagnostic rehearsal never installs a fault."""
    import torch
    ident=worker._dcat_service_identity
    rank=ident['rank']
    check(ident['profile']=='q4-tp2' and ident['tp']==[0,1] and ident['ep'] is None
          and type(rank) is int and rank in (0,1) and ident['plugin'] is ident['measure'] is False
          and worker._dcat_reload_stage==('prepared',operation)
          and not getattr(worker,'_dcat_binding',None),'SCOPE')
    codes,merged=reviewed()
    check('w4' in codes,'W4_NOT_LOADED')
    # Only the separate diagnostic rehearsal builds a reverse-name table.
    # Store integers and names, never modules, views, tensors or frames.
    paths={id(m):p for p,m in worker.model_runner.model.named_modules()}
    dest=Path('/evidence')/f'reload-trace-{rank}.jsonl'
    with dest.open('x',encoding='utf8') as sink:
        probe=Probe(sink,torch.npu.synchronize,merged,paths)
        probe.send('begin',rank=rank,boot=ident['boot'],operation=operation,service=run,
                   diagnostic=MODE,sources=SOURCES,qualification_granted=False)
        completed=False
        try:
            with probe.record(codes):
                yield
            completed=True
        finally:
            probe.send('closed',normal_return=completed,prior=probe.confirmed,
                       counts=dict(probe.counts),pending=probe.slot,recent=list(probe.recent),
                       monitoring_released=sys.monitoring.get_tool(SLOT) is None)
