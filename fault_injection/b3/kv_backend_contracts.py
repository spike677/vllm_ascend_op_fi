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

NAME='b3.row14.key_integer_quant.token_post'
SCATTER='npu::npu_scatter_pa_kv_cache(Tensor key, Tensor value, Tensor(a!) key_cache, Tensor(b!) value_cache, Tensor slot_mapping, *, Tensor? compress_lens=None, Tensor? compress_seq_offsets=None, Tensor? seq_lens=None, str? cache_mode="PA_NZ") -> ()'


class KVBackendContracts(AttentionContracts):
    target_name=NAME

    def begin(self,phase):
        r=self.runtime
        require(phase=='baseline' and r.owner is None,'KV_SURVEY_READONLY_ONLY')
        monitor=getattr(r,'kv_release_monitor',None)
        require(monitor is not None and monitor.capturing and not monitor.tickets,'KV_SURVEY_RELEASE_CAPTURE_REQUIRED')
        super().begin(phase)
        self.observer.remove();self.observer=None
        methods=[];self.head_sources={};self.table_sources=[]
        tables=getattr(getattr(r.runner,'input_batch',None),'block_table',None)
        require(tables is not None and getattr(tables,'block_tables',None),'KV_SURVEY_ACTUAL_BLOCK_TABLE_REQUIRED')
        for group,table in enumerate(tables.block_tables):
            if getattr(table,'is_mamba_group',False):continue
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
        o=KVBackendObserver(r.model,r.runner,rank=r.rank,max_events=100000,max_bytes=128*1024*1024)
        o.configure(r,methods,(SCATTER,FIA));self.observer=o
        return dict(rank=r.rank,phase=phase,sites=len(self.layouts),capture_id=o.capture_id,binding_granted=False)

    def stop(self):
        require(all(hashlib.sha256(pathlib.Path(fn['source_path']).read_bytes()).hexdigest()==fn['source_sha256']
            for row in self.table_sources for fn in row['functions']),'KV_SURVEY_BLOCK_TABLE_SOURCE_CHANGED')
        result=super().stop()
        result.update(schema='dcat.kv-backend-survey.v1',head_sources=self.head_sources,block_table_sources=self.table_sources,
            engine_id=self.runtime.kv_release_monitor.engine_id,engine_sources=self.runtime.kv_release_monitor.sources,
            binding_granted=False)
        result['sha256']=fingerprint({k:v for k,v in result.items() if k!='sha256'})
        return result
