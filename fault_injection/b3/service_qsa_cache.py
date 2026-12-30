"""Qwen4 eager main cache. Never alter LI compressed indices or replay an operator."""
from collections import Counter
import inspect
import sys
import threading

from .bindings.branches import QSA_BRANCHES
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import SqueezeV2, require, _hash
from .service_admission import location_identity
from .service_qsa_input import QSA, OWNER, declared_path, observe_modules, observe_source, _digest
from .service_qsa_pages import geometry, main_rows, gbsa_read
from .service_qsa_state import MainWrite
from .service_text import dispatch, q4_heads, _method

GBSA='vllm_ascend.models.qwen4_exp.gbsa'
LI='vllm_ascend.models.qwen4_exp.lightning_indexer'
DISPATCH='vllm_ascend.models.qwen4_exp.attention_dispatch'
STORE='vllm_ascend.ops.triton.qwen4_exp.qsa'
NATIVE='vllm_ascend.ops.gbsa'
INPUTS='vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation'
SOURCES={
    GBSA:'4e073f6548df93ca4a552121f36f313c20556e423a9cc448009b80fba005dc38',
    LI:'99ed5ef1b50e3d71ff6a5d2e0167b553729f6d2ca7ee26cec605e4cdc863ca14',
    DISPATCH:'ae41a90fb1837993d0393d99c59d0eb2ca44e512b94b767892f92e46de7b39a0',
    STORE:'a8aba52e31834360815826bcdf95d004ffd8e3814d7060b1ec44c6891c2fc057',
    NATIVE:'95916bcc0a106b8d5369592c2f4f342ce616262bb58a7a86862f48def34daf74',
    INPUTS:'a3d31d0cedb79f36cc948957df1192c7193fd436e197a7d70a8d546c3c1c7c90',
}


CACHE_INTERFACE='qsa.main.pages.2'


def _signature(fn, positional, keywords=()):
    try:
        args=inspect.signature(fn)
        params=tuple(args.parameters.values())
        require(not inspect.iscoroutinefunction(fn) and
                tuple(p.name for p in params[:len(positional)])==positional and
                all(p.kind in (p.POSITIONAL_ONLY,p.POSITIONAL_OR_KEYWORD) for p in params[:len(positional)]) and
                all(k in args.parameters and args.parameters[k].kind in
                    (inspect.Parameter.POSITIONAL_OR_KEYWORD,inspect.Parameter.KEYWORD_ONLY)
                    for k in keywords),'CACHE_CALL')
    except (ValueError,TypeError):
        raise ValueError('CACHE_CALL') from None


def cache_candidate(runner,identity,role,*,site=None,evidence=None):
    site=site or declared_path(role,OWNER)
    owner=runner.model.get_submodule(site)
    audit=observe_modules(SOURCES,evidence,reader=_digest,observer=observe_source)
    path=dispatch(owner,role,cache_evidence=audit)
    path.update(interface=CACHE_INTERFACE,owner=site)
    qsa,gbsa,li,plan=(sys.modules[n] for n in (QSA,GBSA,LI,DISPATCH))
    require(owner.layer_name==site+'.attn' and type(owner.impl) is qsa.AscendQSAImpl and
            type(owner.indexer) is qsa.AscendQSAIndexer and not owner.indexer.skip_topk and
            type(owner.indexer.compress_ratio) is int and owner.indexer.compress_ratio>0 and
            qsa.qsa_select_paged_tokens_lightning_v2 is li.qsa_select_paged_tokens_lightning_v2 and
            li.pack_qsa_group_indices_npu is sys.modules[STORE].pack_qsa_group_indices_npu and
            qsa.qsa_store_cache_rows_fused is sys.modules[STORE].qsa_store_cache_rows and
            qsa.qsa_gbsa_attention is plan.qsa_gbsa_attention is gbsa.qsa_gbsa_attention and
            gbsa.generic_block_sparse_attention is sys.modules[NATIVE].generic_block_sparse_attention and
            gbsa.prepare_qsa_gbsa_inputs is sys.modules[INPUTS].prepare_qsa_gbsa_inputs,
            'QSA_CACHE_BINDING')
    for obj,names in ((owner,('_run_qsa',)),(owner.indexer,('forward','_select')),
                      (owner.impl,('do_kv_cache_update','forward','_dispatch_qsa'))):
        for name in names:
            _method(obj,name,getattr(type(obj),name))
    _signature(owner.impl.do_kv_cache_update,('layer','key','value','kv_cache','slot_mapping'),('source_row_map',))
    _signature(li.pack_qsa_group_indices_npu,(),('key','value','key_cache','value_cache','slot_mapping'))
    _signature(gbsa.generic_block_sparse_attention,
               ('q','k','v','sparse_block_idx','sparse_block_count','block_shape'),
               ('block_table','cu_seqlens_q','seqused_kv'))
    ownership=q4_heads(runner,owner,identity)
    state=QsaCache.operands(owner)
    require(state['shape'][2:]==[owner.num_kv_heads,owner.head_dim],'QSA_LOCAL_KV')
    path.update(writers=list(QSA_BRANCHES.names),
                fuse_indexer=owner.fuse_indexer_projection,page_size=state['shape'][1],compress_ratio=owner.indexer.compress_ratio)
    witness=location_identity(identity,site,QsaCache.__name__,ownership,
                              dict(operands=state,role=role.version,dispatch=path))
    return (dict(site=site,method=QsaCache.__name__,role=role.key,dispatch=path,ownership=ownership,
                 witness=witness,replica=state,**({'upstream':audit} if evidence is None else {})),owner,QsaCache)


def same_views(caches,actual):
    # The fused packer flattens dense local heads. Singleton strides may be canonicalized.
    require(len(caches)==len(actual)==2,'QSA_CACHE_PAIR')
    for src,dst in zip(caches,actual,strict=True):
        require(dst.data_ptr()==src.data_ptr() and dst.dtype==src.dtype and dst.device==src.device
                and dst.shape[:2]==src.shape[:2] and dst.stride()[:2]==src.stride()[:2]
                and dst.ndim==4 and dst.shape[2]*dst.shape[3]==src.shape[2]*src.shape[3]
                and dst.stride(-1)==1 and (dst.shape[2]==1 or dst.stride(2)==dst.shape[3]),
                'QSA_CACHE_ALIAS')


class QsaCache(SqueezeV2):
    def __init__(self,runner,module,ops,spec,*,measure=False):
        self._init_schedule(runner,module,ops,spec,measure)
        self.site=declared_path(spec.role,OWNER)
        self.caches=tuple(module.kv_cache)
        self.impl=module.impl
        self.previous={}
        self.active=None
        self.tail_lease=None
        self.fresh=set()
        self.inside=False
        self.totals=Counter()
        self.writers=Counter()
        self.confirmed=Counter()
        self.consumers=Counter()
        self.qsa,self.li,self.gbsa=(sys.modules[n] for n in (QSA,LI,GBSA))

    @staticmethod
    def operands(layer):
        return geometry(layer.kv_cache)

    def bound(self):
        return (self.runner.model.get_submodule(self.site) is self.module and self.module.impl is self.impl and
                len(self.module.kv_cache)==2 and
                all(a is b for a,b in zip(self.caches,self.module.kv_cache,strict=True)))

    def attach(self):
        require(not self.pins and not self.steps and self.bound(),'QSA_CACHE_ATTACH')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs',self.prepare)
            self._bind(self.module,'_run_qsa',self.run)
            for owner,name,handler in QSA_BRANCHES.sites((self,)):
                self._bind(owner,name,getattr(self,handler))
        except Exception:
            self.detach()
            raise

    def detach(self):
        require(self.active is None and not self.inside,'QSA_CACHE_INFLIGHT')
        require(self.tail_lease is None or not self.tail_lease.outstanding,'QSA_TAIL_UNRESTORED')
        super().detach()
        self.previous.clear()
        self.fresh.clear()

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader('q4'),
                    main_writes=dict(self.writers),gbsa=dict(self.consumers),cache=dict(self.totals),
                    tracked=len(self.previous),branch_set=QSA_BRANCHES.receipt(self.confirmed))

    def failed(self,exc):
        label=str(exc)
        self.first_failure=self.first_failure or (label[:160] if label.startswith(('D032_','QSA_','TAIL_','FUSED_','BRANCH_'))
                                                  else type(exc).__name__)
        self.stats.record('FAILED',error=self.first_failure)

    def execute(self,base,scheduler_output,*args,**kwargs):
        def invoke(*a,**kw):
            self.seen=False
            try:
                self.fresh=set(scheduler_output.finished_req_ids)
                self.fresh.update(r.req_id for r in scheduler_output.scheduled_new_reqs)
            except (TypeError,AttributeError) as exc:
                self.failed(exc)
            try:
                return base(*a,**kw)
            finally:
                if not self.seen or self.first_failure:
                    self.previous.clear()
                self.fresh.clear()
        return super().execute(invoke,scheduler_output,*args,**kwargs)

    def owned(self):
        return self.thread==threading.get_ident() and self.frame is not None and not self.first_failure

    def run(self,base,*a,**kw):
        if not self.owned():
            return base(*a,**kw)
        try:
            require(not self.seen and not self.inside and self.bound(),'QSA_CACHE_REENTRY')
            self.seen=True
            meta=self.qsa.get_forward_context().attn_metadata
            if isinstance(meta,list):
                require(len(meta)==1,'QSA_METADATA_GROUPS')
                meta=meta[0]
            main=meta[self.module.layer_name]
            side=meta[self.module.indexer.raw_key_cache.prefix]
            info,schedule=self.frame
            spans=local_spans(info,schedule,main.num_actual_tokens)
            self.rows=main_rows(main,side,spans,info['request_to_state_slot'],self.caches)
            self.mapping=main.slot_mapping
            if all(r.prefill for r in self.rows):
                self.previous.clear()
                self.frame=None
                self.totals['prefill_only']+=1
            else:
                self.inside=True
        except Exception as exc:
            self.failed(exc)
        try:
            # There is exactly one original model invocation, including when a guard rejects.
            out=base(*a,**kw)
            if self.inside and not self.first_failure:
                try:
                    self.finish_step(out)
                except Exception as exc:
                    self.failed(exc)
            return out
        finally:
            self.inside=False
            self.active=self.mapping=self.rows=None

    def stage(self,caches,key,value,slots,source,writer):
        require(self.active is None and source is None and slots is self.mapping,'QSA_WRITE_SOURCE')
        same_views(self.caches,caches)
        path=QSA_BRANCHES.select(writer)
        change=MainWrite(self.spec,self.caches,self.rows,key,value,slots,self.previous,self.fresh,
                         measure=self.measure)
        change.seed()
        change.branch=path.key
        self.writers[path.key]+=1
        self.active=change
        return change

    def independent(self,base,layer,key,value,caches,slots,**kw):
        if self.inside and self.owned():
            try:
                require(layer is self.module,'QSA_CACHE_OWNER')
                change=self.stage(caches,key,value,slots,kw.get('source_row_map'),'independent')
                key,value,slots=change.key,change.value,change.mapping
            except Exception as exc:
                self.failed(exc)
        return base(layer,key,value,caches,slots,**kw)

    def packed(self,base,*a,**kw):
        if self.inside and self.owned() and kw.get('key') is not None:
            try:
                change=self.stage((kw['key_cache'],kw['value_cache']),kw['key'],kw['value'],
                                  kw['slot_mapping'],kw.get('source_row_map'),'lightning_v2')
                kw=dict(kw,key=change.key,value=change.value,slot_mapping=change.mapping)
            except Exception as exc:
                self.failed(exc)
        return base(*a,**kw)

    def read(self,base,q,key,value,indices,counts,blocks,**kw):
        if not (self.inside and self.owned()):
            return base(q,key,value,indices,counts,blocks,**kw)
        change=self.active
        try:
            QSA_BRANCHES.select(getattr(change,'branch',None))
            require(indices.shape[0]==key.shape[2]==self.caches[0].shape[2]
                    and q.shape[0]==indices.shape[1],'QSA_GBSA_ARGUMENTS')
            same_views(self.caches,(key,value))
            # When union prefill is enabled the backend passes a contiguous decode span.
            # The fallback packs every token. The actual table and lengths are checked in both.
            pending=[r for r in change.decoded if r.query not in change.checked]
            n=q.shape[0]
            batch=self.rows if n==len(self.rows) else pending[:n]
            require(len(batch)==n and all(y.query==x.query+1 for x,y in zip(batch,batch[1:])),
                    'QSA_GBSA_SPAN')
            require(len(blocks)==2 and int(blocks[1])==getattr(getattr(self.module,'indexer',None),'compress_ratio',int(blocks[1])),'QSA_GBSA_RATIO')
            visible=gbsa_read(batch,indices,counts,blocks,kw)
            rows=[r for r in batch if not r.prefill]
            change.before_read(rows)
            if change.tail:
                require(self.tail_lease is None,'QSA_TAIL_ACTIVE')
                self.tail_lease=change.tail_lease(rows,visible,self.measure)
        except Exception as exc:
            self.failed(exc)
            return base(q,key,value,indices,counts,blocks,**kw)
        if change.tail:
            lease=self.tail_lease
            try:
                out=lease.call(lambda:base(q,key,value,indices,counts,blocks,**kw))
            except Exception as exc:
                self.failed(exc)
                raise
            finally:
                if not lease.outstanding:
                    self.tail_lease=None
            change.changed_queries.update(t.query for t,*_ in lease.rows)
            change.read_queries.update(t.query for t,*_ in lease.rows)
            change.counters.update(read_tail=len(lease.rows),restored_tail=len(lease.rows),
                                   changed=len(lease.rows),changed_features=lease.changed)
            change.examples.extend(lease.entries[:max(0,8-len(change.examples))])
        else:
            out=base(q,key,value,indices,counts,blocks,**kw)
        try:
            require(out[0].shape==q.shape and ('out' not in kw or out[0] is kw['out']),'QSA_READER_RESULT')
            change.consumed(rows,visible,sample=self.measure)
            self.consumers['out' if 'out' in kw else 'copy']+=1
            if self.measure and change.examples:
                change.output=_hash(out[0])
        except Exception as exc:
            self.failed(exc)
        return out

    def finish_step(self,out):
        change=self.active
        path=QSA_BRANCHES.select(getattr(change,'branch',None))
        require(len(change.checked)==len(change.decoded),'QSA_MISSING_READER')
        self.confirmed[path.key]+=1
        self.previous=change.writes
        self.totals.update(change.counters)
        n=len(change.decoded)
        self.completed+=n
        group=(str(n) if n<=8 else '9+')+'-single'
        self.batches[group]+=1
        self.trace.update(repr([(r.owner.sequence,r.owner.position) for r in change.decoded]).encode())
        hits=change.counters['read_tail' if change.tail else
                             'read_quantized' if change.quant else 'read_misdirected']
        if self.measure and change.examples and group not in self.examples:
            self.examples[group]=dict(reads=change.examples,step=self.steps,output=change.output)
        self.stats.record('CHANGED' if hits else 'NO_OPERAND_CHANGE' if change.tail else 'NO_ADJACENT_READ')
