"""Bind V4.1 attention edges from the release inventory, without executing them.

Index projections are replicated even where the corresponding main Q is
partitioned. A layer that consumes earlier candidates can still produce
both its own query and its own selection for subsequent layers.
"""
from dataclasses import dataclass
from .service_projection_plan import check
from .service_admission import ownership
from .service_profiles import V41
from .environment import fingerprint


def _readers(entries, field):
    owners={}
    for entry in entries:
        source=entry['source']
        readers=entry[field]
        check(readers and readers[0]==source and readers==sorted(set(readers)), 'V41_READERS')
        for i in readers:
            check(i not in owners, 'V41_MULTIPLE_SOURCES')
            owners[i]=source
    return owners


def _methods(obj, names, originals=None):
    for name in names:
        method=getattr(obj,name)
        if originals and (id(obj),name) in originals:
            hook,base=originals[id(obj),name]
            check(method is hook,'V41_REPLACED_HOOK')
            method=base
        check(callable(method), 'V41_METHOD_'+name)
        yield getattr(method,'__func__',method)


def _state_buffers(state, geometry):
    """Pin the four physical buffers, not values left over by reset()."""
    import torch
    rows=state.topk_indices.shape[0]
    buffers=[]
    for name, dims in (
        ('topk_indices',(rows,geometry['index_topk'])),
        ('candidates',(rows,1,geometry['candidate_topk_blocks'])),
        ('candidate_lengths',(rows,1)),('topk_lengths',(rows,1))):
        t=getattr(state,name)
        check(t.dtype==torch.int32 and rows>0 and tuple(t.shape)==dims
              and t.is_contiguous() and not t.is_meta and t.data_ptr()>0, 'V41_STORAGE_'+name)
        buffers.append((t,t.data_ptr(),tuple(t.shape),str(t.device),t.untyped_storage().data_ptr()))
    check(len({b[3] for b in buffers})==1 and len({b[4] for b in buffers})==4, 'V41_BUFFER_ALIAS')
    return tuple(buffers)


@dataclass(frozen=True)
class Layer:
    refs: tuple
    facts: dict


def _query_route(attn, originals=None):
    impl=attn.v41_impl
    overlap=impl.multistream_dsv4_dsa_overlap
    check(type(overlap) is bool, 'V41_OVERLAP')
    if not overlap:
        return 'module',()
    cv=attn.dsa_attn.dsa_attn.impl.cv_wq_b
    check(cv.linear is attn.wq_b and cv._quant_method is attn.wq_b.quant_method,
          'V41_CV_OWNER')
    check(type(cv._has_communication) is bool and cv._is_w8a8_dynamic is True,
          'V41_CV_SCHEME')
    # With no cache rows the same deployment uses the module directly.
    path='cv_module' if cv._has_communication else 'cv_quantize_matmul'
    return path,(cv,*_methods(cv,('quantize','matmul'),originals))


class AttentionLinks:
    """Per-boot references for known paths. Never authorize a write from this view."""
    def __init__(self,cache,runner,identity):
        self.cache=cache
        self.context=runner.vllm_config.compilation_config.static_forward_context
        self.config=cache.geometry
        self.topk=_readers(cache.links['indices'],'topk_readers')
        self.kv=_readers(cache.links['kv'],'readers')
        self.pivot=cache.links['candidates']['source']
        self.tp=tuple(identity['tp'])
        self.rank=identity['rank']
        self.pins={}
        self.failures={}
        self.shared=None
        check(self.tp and all(type(r) is int and r>=0 for r in (*self.tp,self.rank))
              and len(set(self.tp))==len(self.tp) and self.rank in self.tp
              and self.config['num_attention_heads']%len(self.tp)==0,'V41_TP')
        check(cache.profile=='v41' and set(self.topk)==set(self.kv)==
              {i for i,r in enumerate(self.config['compress_ratios']) if r}
              and self.pivot==self.config['candidate_source_layer_id']
              and list(dict.fromkeys(self.topk.values()))==self.config['index_source_layer_ids']
              and list(dict.fromkeys(self.kv.values()))==self.config['kv_source_layer_ids']
              and cache.links['candidates']['readers']==[i for i in self.config['index_source_layer_ids']
                                                        if i>self.pivot], 'V41_ROLES')
        for i in range(self.config['num_hidden_layers']):
            try:
                self.pins[i]=self._pin(runner,i)
            except (TypeError, ValueError, RuntimeError, AttributeError, KeyError, IndexError) as exc:
                self.failures[i]=str(exc)[:150]

    def _pin(self,runner,i,originals=None):
        cfg=self.config
        idx=self.topk.get(i)
        kv=self.kv.get(i)
        query=self.cache.pins['query',i]
        attn=self.cache.model.get_submodule(query.path.rsplit('.',1)[0])
        impl=attn.v41_impl
        prefix=impl.prefix
        role=attn.role
        table=runner.vllm_config.compilation_config.static_forward_context
        root=prefix.rsplit('.layers.',1)[0]
        check(prefix==f'{root}.layers.{i}.self_attn' and attn.prefix==prefix
              and attn.v41_layer_name==prefix+'.v41_attn' and table[attn.v41_layer_name] is attn,
              'V41_DISPATCH_OWNER')
        expected=dict(layer_idx=i,compress_ratio=cfg['compress_ratios'][i],
                      kv_source_layer=kv,index_source_layer=idx,is_kv_source=i==kv,
                      is_index_source=i==idx,is_candidate_source=i==self.pivot,
                      uses_candidate_filter=idx is not None and idx>self.pivot)
        check(impl.role is role and impl.topology is attn.topology
              and attn.topology.layers[i] is role and attn.index_source_layer==idx
              and all(type(getattr(role,k)) is type(v) and getattr(role,k)==v
                      for k,v in expected.items()),'V41_TOPOLOGY')
        check(attn.wq_b is query.methods[0] and (attn.indexer is not None)==(i==idx)
              and getattr(attn,'packed_cache_ops',None) is None, 'V41_PROJECTION')
        heads=cfg['num_attention_heads']//len(self.tp)
        offset=self.tp.index(self.rank)*heads
        check(attn.n_local_heads==heads and tuple(attn.wq_b.weight.shape)==
              (cfg['q_lora_rank'],heads*cfg['head_dim']), 'V41_MAIN_SHARD')
        route,cv=_query_route(attn,originals)
        refs=[attn,impl,role,attn.topology,attn.wq_b,*cv,
              *_methods(impl,('forward','_prepare_inputs_and_caches','_select_sparse_indices',
                              '_forward_attention','_apply_rotary'))]
        partition=None
        if i==idx:
            indexer=attn.indexer
            index=self.cache.pins['index_query',i]
            check(index.methods[0] is indexer.wq_b and indexer.owns_k is (i==kv)
                  and indexer.compress_ratio==expected['compress_ratio']
                  and (indexer.n_heads,indexer.width,indexer.index_topk)==
                      (cfg['index_n_heads'],cfg['index_head_dim'],cfg['index_topk'])
                  and getattr(indexer,'packed_cache_ops',None) is None, 'V41_INDEX_OWNER')
            partition=ownership(runner,indexer.wq_b,V41,self.rank,self.tp)
            refs.extend((indexer,indexer.wq_b,*_methods(indexer,('project_query','apply_query_rope',
                                                             'quantize_query','select_projected'))))
        if kv is not None:
            source=self.cache.model.get_submodule(self.cache.prefix+f'.{kv}.self_attn')
            owner=f'{root}.layers.{kv}.self_attn'
            for field,suffix,buffer in (('long_kv_source_prefix','.long_kv_cache',source.long_kv_cache),
                                        ('index_k_source_prefix','.indexer.k_cache',source.indexer.k_cache)):
                label=owner+suffix
                check(getattr(attn,field)==getattr(impl,field)==label and table[label] is buffer,
                      'V41_CACHE_SOURCE')
                refs.append(buffer)
            check(attn.shared_state is not None and attn.shared_state is source.shared_state
                  and attn.shared_state is self.cache.model.get_submodule(
                      self.cache.prefix+f'.{idx}.self_attn').shared_state,
                  'V41_SHARED_STATE')
            refs.append(attn.shared_state)
            if self.shared is None:
                self.buffers=_state_buffers(attn.shared_state,cfg)
                self.shared=attn.shared_state
            check(self.shared is attn.shared_state,'V41_SHARED_STATE')
        return Layer(tuple(refs), dict(**expected,weight=query.path,local_heads=[offset,offset+heads],
                     index_partition=partition,main_route=route,registration=attn.v41_layer_name,
                     candidate_producer=self.pivot if i==idx and idx>self.pivot else None))

    def view(self,runner,identity,*,wrappers=()):
        """Recheck only declared attention references. No prompt or tensor copies."""
        check(not self.cache.revoked and runner.model is self.cache.model and
              runner.vllm_config.compilation_config.static_forward_context is self.context and
              tuple(identity['tp'])==self.tp and self.rank==identity['rank'], 'V41_REPLICA_CHANGED')
        if self.shared is not None:
            try:
                current=_state_buffers(self.shared,self.config)
                check(all(before[0] is after[0] and before[1:]==after[1:]
                          for before,after in zip(self.buffers,current,strict=True)),
                      'V41_SHARED_REPLACED')
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                for i in self.topk:
                    self.failures.setdefault(i,str(exc)[:150])
        originals={(id(o),key):(wrapper,base) for o,key,wrapper,base,_ in wrappers}
        for i,previous in self.pins.items():
            if i in self.failures:
                continue
            try:
                now=self._pin(runner,i,originals)
                check(now.facts==previous.facts and len(now.refs)==len(previous.refs)
                      and all(x is y for x,y in zip(previous.refs,now.refs)), 'V41_REBOUND')
            except (TypeError, ValueError, RuntimeError, AttributeError, KeyError, IndexError) as exc:
                self.failures[i]=str(exc)[:150]
        valid=[row.facts for i,row in self.pins.items() if i not in self.failures]
        # A local binding can survive a missing upstream registration. Keep
        # these facts visible but do not offer them as an intact reader chain.
        blocked={}
        for i in self.topk:
            sources={self.kv[i],self.topk[i]}
            if self.topk[i]>self.pivot:
                sources.add(self.pivot)
            missing=sources.intersection(self.failures)
            if missing and i not in self.failures:
                blocked[str(i)]=sorted(missing)
        return dict(layers=valid, upstream_unresolved=blocked, unresolved={str(i):reason for i,reason in sorted(self.failures.items())},
                    tp=list(self.tp),rank=self.rank,manifest=self.cache.digest,
                    links_sha256=fingerprint(dict(rows=valid,upstream=blocked,worker=self.cache.identity,
                                                  epoch=self.cache.epoch,manifest=self.cache.digest)),
                    routing_observed=False,consumption_proven=False,qualification_granted=False)


def query_footprint(cache, width, binding):
    """Price both query projections from pinned metadata, with no device read.

    This is a static scope check. It cannot certify NZ packing, available
    workspace, values of derived scales, cache safety or an all-rank ballot.
    Storage keys and addresses never leave this process.
    """
    from .service_snapshot_budget import Region, inventory, OBJECT, BUDGET

    cfg = cache.geometry
    check(type(width) is int and width>0, 'V41_TP')
    heads, rem = divmod(cfg['num_attention_heads'], width)
    check(cache.profile == 'v41' and heads and not rem, 'V41_TP')
    units = dict(query=heads*cfg['head_dim'], index_query=cfg['index_n_heads']*cfg['index_head_dim'])
    regions = {'weight':[], 'weight_scale':[]}
    layout = {}
    gaps = []
    for key, path in cache.logical.items():
        role, _ = key
        if role not in units:
            continue
        pin = cache.pins.get(key)
        if pin is None:
            gaps.append(dict(path=path, reason='UNBOUND'))
            continue
        if pin.split is not None or pin.path!=path or cache.aliases[key]!={key}:
            gaps.append(dict(path=path, reason='UNRESOLVED_STORAGE'))
        if any(label=='scale_bias' for label,_,_ in pin.pointers):
            gaps.append(dict(path=path, reason='UNREVIEWED_DERIVATIVE'))
        size = units[role]
        expected = dict(weight=((cfg['q_lora_rank'],size),'int8'),
                        weight_scale=((size,),'bfloat16'), weight_scale_fp32=((size,),'float32'))
        # Refer to the exact same pinned layout as BoundInventory.view.
        # Neither pointer values nor storage identities go on the wire.
        fields = {}
        layout[path] = dict(pin=fingerprint([(k,d) for k,_,d in pin.pointers]), fields=fields)
        for label, tensor, desc in pin.pointers:
            if label not in expected:
                continue
            field = path+'.'+label
            fields[label] = desc[2]
            mode = 'weight' if label=='weight' else 'weight_scale'
            shape, dtype = expected[label]
            encoding = desc[6].removeprefix('torch.')
            if (desc[3] or desc[4]!=shape or encoding!=dtype or not tensor.is_contiguous()
                    or tensor.requires_grad or desc[2]!=tensor.numel()*tensor.element_size()):
                gaps.append(dict(field=field,reason='PHYSICAL_LAYOUT'))
            regions[mode].append(Region(field,desc[:2],desc[2],encoding,mode,backing=desc[2]))
        if not {'weight','weight_scale'}<=fields.keys():
            gaps.append(dict(path=path,reason='MISSING_OPERAND'))
    modes = {mode:inventory(items,mode,(OBJECT[mode],BUDGET[mode]))
             for mode, items in regions.items() if items}
    return dict(binding=binding, modes=modes, unresolved=gaps, layout=layout,
                layout_sha256=fingerprint(dict(binding=binding,layout=layout)),
                physical_layout_complete=not gaps and modes.keys()==regions.keys(),
                headroom_verified=False, allocated=False, control_enabled=False)
