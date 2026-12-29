"""Opt-in read-only V4.1 index evidence on the isolated validation service.

Observe the actual arguments *under* the projection binding. The observer
does not call a model operation, select another site or change its result.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import threading

import torch

from .quant import same
from .quant_squeeze_v2 import require, _hash
from .service_profiles import V41


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read_rows(runner, metadata, prompts):
    """Only complete, uniquely identifiable prefill spans in the isolated short fixture."""
    n=metadata.swa.num_reqs
    t=metadata.swa.num_actual_tokens
    edges=metadata.swa.query_start_loc[:n+1].tolist()
    pos=metadata.positions[:t].tolist()
    tokens=runner.input_ids.gpu[:t].tolist()
    batch=runner.input_batch
    ids=tuple(batch.req_ids)
    require(0<n<=8 and len(ids)==n==len(set(ids)) and all(ids) and
            batch.req_id_to_index=={v:i for i,v in enumerate(ids)}
            and int(batch.num_reqs)==n and edges==runner.query_start_loc.np[:n+1].tolist()
            and len(edges)==n+1 and edges[0]==0 and edges[-1]==t and len(tokens)==len(pos)==t,
            'INDEX_BATCH')
    rows={}
    members=[]
    for j,(a,b) in enumerate(zip(edges,edges[1:])):
        require(a<b and pos[a:b]==list(range(pos[a],pos[a]+b-a)), 'INDEX_POSITIONS')
        # Skip decode and chunk continuations. Never manufacture a full prefill
        # witness by combining different forwards.
        if pos[a]!=0 or b-a<=1:
            continue
        request=tokens[a:b]
        if request not in prompts:
            continue
        require(prompts.count(request)==1 and
                batch.token_ids_cpu[j,:b-a].tolist()==request,'INDEX_INPUT')
        prefix=digest(request)
        require(prefix not in members, 'INDEX_DUPLICATE_PREFIX')
        members.append(prefix)
        rows[b-1]=dict(choice=prompts.index(request),slot=j,prefix=prefix,
                       position=pos[b-1],span_start=0,span_end=b-a)
    # Incomplete spans cannot witness either a shared scale or its control.
    if len(rows)!=n:
        return {}
    for row in rows.values():
        row.update(batch=n,members=sorted(members))
    return rows


def pages(cache,table,ids):
    """Hash live compressed pages in logical order, without reading spare slots."""
    require(cache.ndim in (3,4) and cache.shape[1]>0, 'INDEX_CACHE_LAYOUT')
    size=cache.shape[1]
    slots=[]
    for token in ids:
        i,k=divmod(token,size)
        require(i<len(table) and 0<table[i]<len(cache),'INDEX_PAGE')
        slots.append([table[i],k])
    require(bool(slots) and len(set(map(tuple,slots)))==len(slots),'INDEX_CACHE_ALIAS')
    index=torch.tensor(slots,dtype=torch.long,device=cache.device)
    return slots,_hash(cache[index[:,0],index[:,1]])


def active_layout(config):
    keys=('num_hidden_layers','num_attention_heads','index_n_heads','index_head_dim',
          'index_topk','compress_ratios','kv_source_layer_ids','index_source_layer_ids',
          'candidate_source_layer_id','candidate_topk_blocks','candidate_block_size',
          'engram_layer_ids','sliding_window')
    return {k:getattr(config,k) for k in keys}

class IndexTrace:
    """An isolated-only observer with no control methods or product authorization."""

    def __init__(self, runner, identity, root):
        import torch_npu
        require(os.environ.get('DCAT_SERVICE_MEASURE')=='isolated' and
                identity['profile']=='v41-tp2-ep2' and identity['measure'] and identity['eager'] and
                not identity['async_scheduling'] and not identity['prefix'] and identity['capacity']==8,
                'INDEX_MEASUREMENT_ONLY')
        self.runner=runner
        config=runner.vllm_config.model_config.hf_text_config
        layout=active_layout(config)
        self.layer=V41.index_source(config)
        suffix=V41.path.format(layer=self.layer)
        (path,linear),=[(n,m) for n,m in runner.model.named_modules(remove_duplicate=False)
                        if n==suffix or n.endswith('.'+suffix)]
        self.attn=runner.model.get_submodule(path.rsplit('.',2)[0])
        self.impl=self.attn.v41_impl
        self.indexer=self.attn.indexer
        self.ops=torch.ops._C_ascend
        require(linear is self.indexer.wq_b and self.impl.role.is_index_source and
                self.impl.role.is_kv_source and self.impl.role.compress_ratio==2 and
                self.impl.topology.index_topk==self.indexer.index_topk==config.index_topk==512 and
                self.attn.packed_cache_ops is None and self.indexer.packed_cache_ops is None,
                'INDEX_SOURCE_BINDING')
        self.marker=root/'index-request.json'
        self.output=root/('index-rank-'+str(identity['rank']))
        self.output.mkdir(mode=0o700)
        self.software=identity['software']['sha256']
        self.rank=identity['rank']
        self.topology=digest(layout)
        self.owner=self.current=None
        self.calls=self.bytes=self.reports=0
        self.ordinal=0
        self.last_marker=None
        self.failure=None
        self.pins=[]
        module=sys.modules[type(self.indexer).__module__]
        header=dict(layout=layout,topology=self.topology,site=path,software=self.software,
                    rank=self.rank,boot=identity['boot'],tp=identity['tp'],ep=identity['ep'],
                    index_source=self.impl.index_k_source_prefix,
                    long_source=self.impl.long_kv_source_prefix)
        (self.output/'binding.json').write_text(json.dumps(header,sort_keys=True))
        try:
            self.bind(self.impl,'forward','forward')
            self.bind(self.impl,'_prepare_inputs_and_caches','inputs')
            self.bind(self.indexer,'project_query','projection')
            self.bind(torch_npu,'npu_quant_matmul','qmm')
            self.bind(self.ops,'npu_quant_lightning_indexer_v3','qli')
            self.bind(module,'prepare_indexer_indices','prepare')
            self.bind(self.ops,'npu_sparse_flash_mla','mla')
        except Exception:
            self.detach()
            raise

    def bind(self,obj,name,stage):
        original=getattr(obj,name)
        require(callable(original) and not hasattr(original,'_index_trace'), 'INDEX_ALREADY_BOUND')
        def observe(*args,**kwargs):
            return self.call(stage,original,args,kwargs)
        observe._index_trace=True
        self.pins.append((obj,name,original,observe,name in vars(obj)))
        setattr(obj,name,observe)

    def detach(self):
        for obj,name,original,wrapper,owned in reversed(self.pins):
            require(getattr(obj,name) is wrapper,'INDEX_OWNERSHIP')
            if owned:
                setattr(obj,name,original)
            else:
                delattr(obj,name)
        self.pins.clear()

    def fail(self,err):
        # Never replace a model exception or retry an operation after an observer failure.
        self.current=None
        if self.failure is None:
            reason=str(err)
            self.failure=reason[:120] if reason.startswith('INDEX_') else type(err).__name__
            try:
                (self.output/'failed.json').write_text(json.dumps(self.status()))
            except OSError:
                pass

    def status(self):
        return dict(calls=self.calls,written=self.reports,bytes=self.bytes,failed=self.failure)

    def call(self,stage,base,args,kw):
        if self.failure is not None:
            return base(*args,**kw)
        thread=threading.get_ident()
        start=stage=='forward'
        if start:
            try:
                require(self.owner is None,'INDEX_OVERLAP')
                path=self.marker
                if path.is_file():
                    raw=path.read_bytes()
                    require(len(raw)<32768,'INDEX_MARKER')
                    marker=json.loads(raw)
                    require(marker['phase'] in ('off','on','restored') and
                            0<len(marker['prompts'])<=8 and sum(map(len,marker['prompts']))<=2048,
                            'INDEX_MARKER')
                    self.calls+=1
                    require(self.calls<=1024,'INDEX_CALL_BUDGET')
                    epoch=digest(marker)
                    self.ordinal=self.ordinal+1 if epoch==self.last_marker else 1
                    self.last_marker=epoch
                    self.current=dict(marker=marker,step=self.calls,ordinal=self.ordinal)
                    self.owner=thread
            except Exception as exc:
                self.fail(exc)
        if thread!=self.owner:
            return base(*args,**kw)
        try:
            c=self.current
            try:
                watch=self.before(c,stage,args,kw) if c is not None else False
            except Exception as exc:
                self.fail(exc)
                watch=False
            result=base(*args,**kw)
            if watch and self.current is c:
                try:
                    self.after(c,stage,args,kw,result)
                except Exception as exc:
                    self.fail(exc)
            return result
        finally:
            if start:
                self.current=self.owner=None

    def before(self,c,stage,args,kw):
        if stage=='forward':
            require(args[0] is self.attn,'INDEX_FORWARD_OWNER')
            return True
        if stage=='inputs':
            attn,_,md,_=args
            require(attn is self.attn and 'rows' not in c,'INDEX_REENTRY')
            rows=read_rows(self.runner,md,c['marker']['prompts'])
            if not rows:
                return False
            c.update(rows=rows,md=md,events=[],edges=md.swa.query_start_loc[:md.swa.num_reqs+1].tolist())
            for row in rows.values():
                row.update(rank=self.rank,layer=self.layer,software=self.software,topology=self.topology,
                           ratio=2,topk=512,forward=c['ordinal'],worker_step=c['step'])
                for field in ('phase','variant','case','deployment'):
                    row[field]=c['marker'][field]
            return True
        if not c.get('rows'):
            return False
        if stage=='projection':
            require(not c['events'],'INDEX_PROJECTION_ORDER')
            c['projecting']=True
        elif stage=='qmm':
            if not c.get('projecting'):
                return False
            require(not c['events'] and len(args)<=3,'INDEX_QMM_ORDER')
            values=dict(kw)
            values.update(zip(('x1','x2','scale'),args))
            layer=self.indexer.wq_b
            require(same(values['x2'],layer.weight) and same(values['scale'],layer.weight_scale)
                    and len(values['x1'])==len(values['pertoken_scale'])==c['edges'][-1],
                    'INDEX_QMM_ARGUMENTS')
            w=_hash(layer.weight)
            s=_hash(layer.weight_scale)
            for i,row in c['rows'].items():
                row.update(qmm_codes=_hash(values['x1'][i:i+1]),qmm_scales=_hash(values['pertoken_scale'][i:i+1]),
                           weight=w,weight_scale=s)
        elif stage=='qli':
            require(c['events']==['qmm','projected','inputs'],'INDEX_QLI_ORDER')
            query,key,weights,scale,key_scale,topk,mode=args
            k,s=self.indexer.k_cache.kv_cache[0]
            prepared=c['prepared']
            require(topk==512 and mode==2 and kw['cmp_ratio']==2 and kw['layout_q']=='TND' and
                    kw['layout_k']=='PA_BBND' and kw['cu_seqlens_q'][:len(c['edges'])].tolist()==c['edges']
                    and same(query,prepared.quantized_query) and same(scale,prepared.query_scale)
                    and same(key,k) and same(key_scale,s.squeeze(-1)),'INDEX_QLI_ARGUMENTS')
            for i,row in c['rows'].items():
                j=row['slot']
                n=int(kw['seqused_k'][j])
                require(n==row['span_end']//2 and int(kw['cmp_residual_k'][j])==row['span_end']%2,
                        'INDEX_QLI_LENGTH')
                table=kw['block_table'][j].tolist()
                _,key_sha=pages(key,table,range(n))
                _,scale_sha=pages(key_scale,table,range(n))
                row.update(query=_hash(query[i:i+1]),query_scale=_hash(scale[i:i+1]),
                           qli_table=table[:(n+key.size(1)-1)//key.size(1)],
                           index_weights=_hash(weights[i:i+1]),qli_keys=key_sha,qli_scales=scale_sha)
        elif stage=='prepare':
            raw,positions,ratio=args
            require(c['events'][-1]=='qli' and ratio==2 and same(raw,c.pop('raw').squeeze(1))
                    and same(kw['indices_output'],self.attn.shared_state.topk_indices[:len(raw)]),
                    'INDEX_PREPARE_ARGUMENTS')
            for i,row in c['rows'].items():
                require(int(positions[i])==row['position'],'INDEX_SELECTED_POSITION')
        elif stage=='mla':
            require(c['events'][-1]=='prepared' and len(args)==1 and same(args[0],c['q']) and
                    kw['cmp_ratio']==2 and kw['cu_seqlens_q'].tolist()==c['edges'] and
                    same(kw['cmp_kv'],self.attn.long_kv_cache.kv_cache[0]),'INDEX_MLA_ARGUMENTS')
            cache=kw['cmp_kv']
            require(cache.ndim==4 and cache.shape[2:]==(1,512),'INDEX_COMPRESSED_PAGE')
            for i,row in c['rows'].items():
                j=row['slot']
                ml=kw['cmp_sparse_indices'][i,0].tolist()
                n=int(kw['seqused_cmp_kv'][j])
                table=kw['cmp_block_table'][j].tolist()[:(n+cache.size(1)-1)//cache.size(1)]
                ids=sorted({idx for idx in ml if idx>=0})
                require(n==row['span_end']//2 and ids and ids[-1]<n,'INDEX_MLA_LENGTH')
                slots,sha=pages(cache,table,ids)
                row.update(mla=ml,mla_q=_hash(args[0][i:i+1]),end_cmp=n,
                           residual=int(kw['cmp_residual_kv'][j]),cmp_table=table,
                           page_size=cache.size(1),page_count=len(cache),selected_slots=slots,selected_kv=sha)
        return True

    def after(self,c,stage,args,kw,result):
        rows=c.get('rows')
        if not rows:
            return
        if stage=='qmm':
            for i,row in rows.items():
                row['qmm_output']=_hash(result[i:i+1])
            c.update(product=result)
            c['events'].append('qmm')
        elif stage=='projection':
            require(c['events']==['qmm'] and same(result,c.pop('product').unflatten(-1,(32,128))),
                    'INDEX_PROJECTED_SHAPE')
            c['projecting']=False
            c['events'].append('projected')
        elif stage=='inputs':
            q,qr,prepared=result
            c.update(q=q,prepared=prepared)
            for i,row in rows.items():
                row.update(qr=_hash(qr[i:i+1]),projected_query=_hash(prepared.query[i:i+1]))
            c['events'].append('inputs')
        elif stage=='qli':
            selected,_,_=result
            for i,row in rows.items():
                row.update(raw=selected[i,0].tolist(),qli_consumed=True)
            c['raw']=selected
            c['events'].append('qli')
        elif stage=='prepare':
            require(same(kw['indices_output'],result),'INDEX_PREPARED_OUTPUT')
            lengths=kw.get('lengths_output')
            for i,row in rows.items():
                row.update(prepared=result[i].tolist(),length=None if lengths is None else int(lengths[i]))
            c['events'].append('prepared')
        elif stage=='mla':
            for i,row in rows.items():
                row.update(mla_output=_hash(result[0][i:i+1]),mla_consumed=True)
            c['events'].append('mla')
        elif stage=='forward':
            require(c['events']==['qmm','projected','inputs','qli','prepared','mla'],'INDEX_INCOMPLETE')
            content=json.dumps(list(rows.values()),sort_keys=True,separators=(',',':')).encode()
            require(self.bytes+len(content)<=32*2**20,'INDEX_BYTES')
            with (self.output/('%05d.json'%c['step'])).open('xb') as stream:
                stream.write(content)
            self.bytes+=len(content)
            self.reports+=1
