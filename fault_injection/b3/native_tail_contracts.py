"""Read-only actual KV writer/reader survey joined to Engine page tickets.

This adapter grants no binding. Fault activation remains unavailable until the
actual writer/reader, head ownership and restoration joins have been reviewed.
"""
import hashlib
import inspect
import pathlib
from .attention_contracts import AttentionContracts,original_method
from .attention_fia_contract import FIA
from .kv_backend_observer import KVBackendObserver
from .environment import fingerprint
from .foundation_binding import require

NAME='b3.row41.kv_tail_corruption'
SCATTER='npu::npu_scatter_pa_kv_cache(Tensor key, Tensor value, Tensor(a!) key_cache, Tensor(b!) value_cache, Tensor slot_mapping, *, Tensor? compress_lens=None, Tensor? compress_seq_offsets=None, Tensor? seq_lens=None, str? cache_mode="PA_NZ") -> ()'


from .native_tail_observer import TailCalls
from .native import configuration
from .native_row26_contracts import LIBRARY_SHA,FROZEN
from .kv_backend_contracts import KVBackendContracts

class NativeTailContracts(KVBackendContracts):
    target_name=NAME

    def begin(self,phase):
        misdirect=pre_rope=False
        r=self.runtime
        require(not (misdirect and pre_rope),'KV_CAPTURE_SINGLE_EXTRA_CONTRACT')
        require(phase in ('baseline','fault','restored') and (r.owner is not None)==(phase=='fault'),'KV_CAPTURE_OWNER_PHASE')
        require(phase!='fault' or r.recipe['kind']=='native_kv','KV_CAPTURE_RECIPE_REQUIRED')
        self.target_name=r.recipe['name'] if phase=='fault' else NAME
        monitor=getattr(r,'kv_release_monitor',None)
        require(monitor is not None and monitor.capturing and not monitor.tickets,'KV_SURVEY_RELEASE_CAPTURE_REQUIRED')
        AttentionContracts.begin(self,phase)
        self.observer.remove();self.observer=None
        methods=[];self.head_sources={};self.table_sources=[];self.route_sources={};self.fact_objects=[];self.table_objects=[];self.cache_objects=[]
        tables=getattr(getattr(r.runner,'input_batch',None),'block_table',None)
        require(tables is not None and getattr(tables,'block_tables',None),'KV_SURVEY_ACTUAL_BLOCK_TABLE_REQUIRED')
        for group,table in enumerate(tables.block_tables):
            if getattr(table,'is_mamba_group',False):continue
            fields={n:getattr(table,n,None) for n in ('physical_block_size','logical_block_size','blocks_per_phys_block',
                'block_size','use_hybrid_blocks','dcp_world_size','dcp_rank')}
            self.table_objects.append((tables,group,table,fields))
            functions=[]
            for name in ('_convert_physical_to_logical_blocks','compute_slot_mapping'):
                fn=getattr(table,name,None)
                require(inspect.ismethod(fn) and fn.__self__ is table
                    and fn.__func__ is getattr(type(table),name,None),'KV_SURVEY_BLOCK_TABLE_METHOD')
                path=inspect.getsourcefile(fn.__func__);require(path is not None,'KV_SURVEY_BLOCK_TABLE_SOURCE')
                self.refs.extend([(table,name,fn.__func__,table),(type(table),name,fn.__func__,None)])
                functions.append(dict(name=name,module=fn.__module__,qualname=fn.__qualname__,source_path=path,
                    source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
            self.table_sources.append(dict(group=group,type=type(table).__module__+'.'+type(table).__qualname__,functions=functions))
        for site,module in r.target_cache[NAME]:
            impl=module.impl
            self.refs.append((module,'impl',impl,None))
            from .kv_cache_identity import remember
            self.cache_objects.append((impl,remember(impl)))
            require(getattr(impl,'kv_sharing_target_layer_name',None) is None,'KV_SURVEY_SHARED_CACHE_UNREVIEWED')
            for name,kind in (('reshape_and_cache','writer'),('forward_impl','reader')):
                original=original_method(r,impl,name);methods.append((site,impl,kind,original))
                actual=getattr(impl,name)
                self.refs.extend([(impl,name,getattr(actual,'__func__',actual),getattr(actual,'__self__',None)),(type(impl),name,original.__func__,None)])
                path=inspect.getsourcefile(original.__func__);require(path is not None,'KV_SURVEY_SOURCE_REQUIRED')
                self.sources[site].append(dict(name=name,source_path=path,source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
            parent=r.modules.get(site.rsplit('.',1)[0]);projection=getattr(parent,'qkv_proj',None)
            # Facts only: no guessed head IDs and no assertion of eligibility.
            self.head_sources[site]=dict(parent_type=None if parent is None else type(parent).__module__+'.'+type(parent).__qualname__,
                projection_type=None if projection is None else type(projection).__module__+'.'+type(projection).__qualname__,
                fields={n:getattr(projection,n,None) for n in ('total_num_kv_heads','num_kv_heads','num_kv_head_replicas','head_size','v_head_size','tp_rank','tp_size')})
            from .kv_head_sources import collect
            loaders,refs,sources=collect(projection)
            self.head_sources[site]['loader_identity']=loaders
            self.refs.extend(refs);self.sources[site].extend(sources)
            from .kv_route_sources import collect as route_collect
            forward=original_method(r,impl,'forward_impl').__func__
            route,refs,sources=route_collect(impl,forward)
            self.route_sources[site]=route
            self.refs.extend(refs);self.sources[site].extend(sources)
            self.fact_objects.append((site,projection,impl,forward))
            if parent is not None:self.refs.append((parent,'qkv_proj',projection,None))
        o=KVBackendObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        self.misdirect_refs=[];self.misdirect_sources=[]
        self.pre_rope_refs=[];self.pre_rope_sources=[];self.pre_rope_parents={};self.pre_rope_layouts={};self.pre_rope_caches={}
        if misdirect:
            require(phase!='fault' or r.recipe['handler']=='misdirect','KV_MISDIRECT_CAPTURE_RECIPE')
            from .kv_misdirect_sources import collect as misdirect_collect
            self.misdirect_refs,self.misdirect_sources=misdirect_collect()
        if pre_rope:
            require(phase!='fault' or r.recipe.get('scale_source')=='pre','PRE_ROPE_CAPTURE_RECIPE')
            self.pre_rope_parents={site:r.modules[site.rsplit('.',1)[0]] for site in self.layouts}
            from .pre_rope_sources import collect as pre_collect
            self.pre_rope_refs,self.pre_rope_sources,self.pre_rope_layouts,self.pre_rope_caches=pre_collect(r,self.pre_rope_parents)
        try:o.configure(r,methods,(SCATTER,FIA),misdirect_baseline=misdirect and phase=='baseline',
            pre_rope_parents=self.pre_rope_parents if pre_rope else None)
        except BaseException:o.remove();raise
        self.observer=o
        try:
            self._native_identity()
            o.native_tail=TailCalls(o,r,baseline=phase!='fault')
            r.kv_backend_contracts.observer=o
        except BaseException:
            o.remove();self.observer=None;raise
        return dict(rank=r.rank,phase=phase,sites=len(self.layouts),capture_id=o.capture_id,binding_granted=False)

    def _native_identity(self):
        from . import native
        from fault_injection.engines.native_regions import NativeRegions
        self.config=configuration()
        require(self.config==self.runtime.native_config and self.config['sha256']==LIBRARY_SHA,'NATIVE41_LIBRARY')
        path=inspect.getsourcefile(native)
        require(hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()==FROZEN['native'],'NATIVE41_ORIGINAL_HANDLER')
        frozen=[dict(source_path=path,source_sha256=FROZEN['native']),dict(source_path=self.config['path'],source_sha256=LIBRARY_SHA)]
        for name in ('acquire','apply','consumed','restore'):
            fn=getattr(NativeRegions,name);self.refs.append((NativeRegions,name,fn,None))
            path=inspect.getsourcefile(fn)
            frozen.append(dict(source_path=path,source_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()))
        for site in self.layouts:self.sources[site].extend(frozen)

    def stop(self):
        require(self.runtime.kv_backend_contracts.observer is self.observer,'NATIVE41_OBSERVER_OWNER')
        result=super().stop();self.runtime.kv_backend_contracts.observer=None
        result.update(schema='dcat.native-tail-contract.v1',native_library=self.config)
        result['sha256']=fingerprint({k:v for k,v in result.items() if k!='sha256'})
        return result

    def check_current(self,*,bound=True):
        super().check_current(bound=bound)
        require(configuration()==self.config==self.runtime.native_config,'NATIVE41_STARTUP_CHANGED')
