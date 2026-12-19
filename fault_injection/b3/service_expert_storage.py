"""Read-only footprints of pinned MoE storage. No permission or weight transfers.

A pointer is only meaningful on its own Worker. Count actual allocations once
within that Worker, even if a fused implementation also exposes a view list.
For a view, charge the backing. Neither a shared address nor equal size is
sufficient evidence of a safe write or its downstream reader.
"""
from collections import Counter, defaultdict

from .service_snapshot_budget import OBJECT, BUDGET

# Actual names of the framework's post-load readers, including configurations
# which remove the original field after building the register of experts.
LEAVES = ('w13_weight','w2_weight','w13_weight_scale','w2_weight_scale',
          'w13_scale_bias','w2_scale_bias')
FUSED = ('fused_w1_scale','fused_w2_scale')
MARKERS = ('fused_w1_scale_bias','fused_w2_scale_bias')
LISTED = LEAVES + ('w13_weight_scale_fp32',) + FUSED
OFFSETS = ('w13_weight_offset','w2_weight_offset')
FIELDS = (LEAVES + ('w13_weight_scale_fp32',) + OFFSETS
          + FUSED + MARKERS + tuple(k+'_list' for k in LISTED)
          + tuple('cann_mega_moe_'+k+'_list' for k in LEAVES+FUSED))
KIND = {key: 'weight' if key.endswith('_weight') else 'weight_scale'
        if key.endswith(('_scale','_scale_fp32')) else 'protected'
        for key in LEAVES+FUSED+MARKERS+('w13_weight_scale_fp32','w13_weight_offset',
                                        'w2_weight_offset','ascend_expert_map')}


def field_kind(label):
    name = label.partition('.')[0].removeprefix('cann_mega_moe_').removesuffix('_list')
    return KIND[name]


def _summarize(stores, kind):
    objects=[(s,fields) for s,fields in stores.items() if kind in fields['kinds']]
    oversized=sum(1 for _,x in objects if x['size']>OBJECT[kind])
    size=sum(x['size'] for _,x in objects)
    return dict(allocations=len(objects),resident_bytes=size,
                object_limit=OBJECT[kind],rank_limit=BUDGET[kind],
                largest=max((x['size'] for _,x in objects),default=0),
                oversized=oversized,rank_excess=max(0,size-BUDGET[kind]),
                shared_with_other_roles=sum(1 for _,x in objects if len(x['kinds'])>1))


def footprint(records):
    """Consume (layer, field, backing token, backing bytes, dtype, offset).

    The result bounds storage of all declared candidates. These are neither
    selected operands nor workspace estimates. Unresolved entries stay visible.
    """
    stores={}
    labels=set()
    detail=defaultdict(Counter)
    views=Counter()
    families=defaultdict(set)
    for layer,label,token,size,dtype,offset in records:
        key=(layer,label)
        if (type(layer) is not int or layer<0 or key in labels or type(size) is not int
                or size<=0 or type(offset) is not int or offset<0 or not dtype or token is None):
            raise ValueError('EXPERT_STORAGE_RECORD')
        labels.add(key)
        kind=field_kind(label)
        item=stores.setdefault(token,dict(size=size,kinds=set(),views=0))
        if item['size']!=size:
            raise ValueError('EXPERT_STORAGE_SIZE')
        item['kinds'].add(kind)
        item['views']+=1
        name=label.partition('.')[0]
        detail[name][dtype]+=1
        views[name]+=int(offset!=0)
        families[name].add(token)
    counts={k:_summarize(stores,k) for k in ('weight','weight_scale')}
    fields={name:dict(dtypes=dict(c),nonzero_offsets=views[name],
                      allocations=len(families[name]),
                      backing_bytes=sum(stores[k]['size'] for k in families[name]))
            for name,c in sorted(detail.items())}
    return dict(**counts,fields=fields,allocations=len(stores),
                shared_backings=sum(1 for i in stores.values() if i['views']>1),
                includes_protected_bytes=sum(i['size'] for i in stores.values()),
                actual_readers_proven=False,executable=False,qualification_granted=False)


def bound_footprint(cache):
    """Use only the installed list of pinned attributes in this generation."""
    layers=[]
    issues=[]
    markers=Counter()
    records=[]
    for key in cache.logical:
        if key[0]!='experts':
            continue
        i=key[1]
        pin=cache.pins.get(key)
        if pin is None:
            issues.append(dict(layer=i,reason=cache.rejected[key]))
            continue
        layers.append(i)
        observed=set()
        for name,_,desc in pin.pointers:
            leaf=name.partition('.')[0]
            if not desc[2]:
                markers[leaf]+=1
                continue
            observed.add(leaf.removeprefix('cann_mega_moe_').removesuffix('_list'))
            records.append((i,name,desc[:2],desc[2],desc[6],desc[3]))
        for side,op in (('w13','w1'),('w2','w2')):
            if not observed.intersection({side+'_weight_scale',side+'_weight_scale_fp32',
                                          'fused_'+op+'_scale'}):
                issues.append(dict(layer=i,reason='NO_DECLARED_SCALE_'+side))
    return dict(footprint(records),layers=layers,unresolved=issues,empty_bias_markers=dict(markers))

def split_inventory(cache, fmt):
    """Physical descriptors of declared routed fields, with Worker-local alias numbers.

    This observation reads metadata only. A budget for one field is not permission
    to select it independently of tied fields or a second consumer.
    """
    result=bound_footprint(cache)
    aliases={}
    entries=[]
    for layer in result['layers']:
        pin=cache.pins['experts',layer]
        pin.check_live(cache.model,cache.prefix)
        fields={}
        for key,value,info in pin.pointers:
            if not info[2]:
                continue
            kind=field_kind(key)
            ix=aliases.setdefault(info[:2],len(aliases))
            fields[key]=dict(storage=ix,bytes=info[2],offset=info[3],shape=list(info[4]),
                             stride=list(info[5]),dtype=info[6],format=int(fmt(value)),kind=kind,
                             exceeds_object=kind in OBJECT and info[2]>OBJECT[kind])
        entries.append(dict(layer=layer,path=pin.path,fields=fields))
    return dict(result,layout=entries)

def _slot_fact(pin, group, n, hidden, inner, encoding):
    """Read only the short integer routing map. Never move an operand or a scale."""
    import torch
    from .service_expert_ownership import local_experts, natural, require
    layer = pin.methods[0]
    cfg = layer.moe_config
    ep = group['ep']
    slots = cfg.num_local_experts
    # The FFN owns whole experts here. Service TP is checked separately in
    # the roster and may have more than one member in each replica.
    require(all(natural(getattr(cfg,k,None)) for k in ('ep_size','ep_rank','dp_size','dp_rank',
            'tp_size','tp_rank','num_experts')) and cfg.ep_size==len(ep) and cfg.ep_rank==ep.index(group['rank'])
            and cfg.dp_size==len(group['dp']) and cfg.dp_rank==group['engine']
            and cfg.tp_size==1 and cfg.tp_rank==0, 'EP_LAYER_GROUP')
    require(natural(slots) and slots*len(ep)==n and cfg.num_experts==n
            and getattr(layer,'global_redundant_expert_num',None)==0
            and not getattr(layer,'dynamic_eplb',False)
            and getattr(layer,'log2phy',None) is None
            and not getattr(layer,'mix_placement',False)
            and getattr(getattr(layer,'router',None),'eplb_state',None) is None,
            'EP_DYNAMIC_OR_MIXED_PLACEMENT')
    mapping = layer.ascend_expert_map
    fields = {label:value for label,value,_ in pin.pointers}
    require(isinstance(mapping,torch.Tensor) and fields.get('ascend_expert_map') is mapping
            and mapping.dtype in (torch.int32,torch.int64) and mapping.shape==(n,)
            and mapping.is_contiguous() and mapping.storage_offset()==0
            and mapping.untyped_storage().nbytes()==n*mapping.element_size()
            and all(value.device!=mapping.device or
                    value.untyped_storage().data_ptr()!=mapping.untyped_storage().data_ptr()
                    for label,value in fields.items() if label!='ascend_expert_map'),
            'EP_LAYER_MAP')
    require(natural(inner) and inner and natural(hidden) and hidden,'EP_LAYER_WIDTH')
    if encoding=='W4A8_DYNAMIC':
        from .service_expert_binding import dimensions
        # Layout validation belongs to the stack. A CPU fixture has no NPU format.
        def fmt(t):
            if t is mapping and t.device.type=='cpu':
                return 2
            import torch_npu
            return torch_npu.get_npu_format(t)
        dimensions(pin,slots,hidden,inner,fmt,mapping=mapping)
        form = 'packed_w4'
    elif encoding=='W8A8_DYNAMIC':
        from .service_expert_w8 import describe
        gate, down = describe(pin)
        require(gate.slots==down.slots==slots and gate.channels==2*inner
                and down.channels==hidden,'EP_W8_GEOMETRY')
        form = 'mega_views' if gate.aliases else 'stacked' if gate.base else 'listed'
    else:
        raise ValueError('EP_ENCODING')
    # Local ordinal, global expert and EP position are three separate identities.
    table = mapping.detach().tolist()
    ids = local_experts(table,n,slots)
    static = getattr(layer,'_static_logical_to_local_slot',None)
    if static is not None:
        require(type(static) is dict and all(natural(i) and i<n and type(v) is int
                for i,v in static.items()) and [static.get(i,-1) for i in range(n)]==table,
                'EP_STATIC_SLOT_DRIFT')
    sp = getattr(cfg,'is_sequence_parallel',None)
    record=dict(slots=slots, physical_ids=list(ids), storage_form=form,
                hidden=hidden, intermediate=inner, sp=sp if type(sp) is bool else None)
    from .service_expert_domain import owner_domains, storage_proof, verify_sizes
    try:
        domains=owner_domains(form,slots,hidden,inner,None if form=='packed_w4' else (gate,down))
        proof=storage_proof(domains,fields)
        verify_sizes(dict(record,operands=proof))
        record['operands']=proof
    except (KeyError,ValueError,TypeError,RuntimeError) as exc:
        # Keep independently valid slot evidence on an incomplete field inventory.
        record['field_reason']=str(exc)[:120] or type(exc).__name__
    return record


def bound_expert_slots(cache, identity, binding, text_config):
    """Capture declared routed layers on a read-only DP census, with per-layer gaps."""
    from .environment import fingerprint
    group = identity['replica']
    n = cache.geometry['num_experts' if cache.profile=='q4' else 'n_routed_experts']
    inner = getattr(text_config,'moe_intermediate_size',None)
    hidden = cache.geometry['hidden_size']
    encoding, = cache.expert_formats
    facts = []
    for key in sorted(cache.logical):
        if key[0]!='experts':
            continue
        data = dict(layer=key[1])
        pin = cache.pins.get(key)
        if pin is None:
            data.update(reason=cache.rejected[key])
        elif cache.aliases[key]-{key}:
            data.update(reason='EP_SHARED_STORAGE')
        else:
            try:
                data.update(_slot_fact(pin,group,n,hidden,inner,encoding))
            except (AttributeError,ValueError,TypeError,RuntimeError,IndexError,KeyError,ImportError) as exc:
                data.update(reason=str(exc)[:120] or type(exc).__name__)
        facts.append(data)
    data = dict(rank=identity['rank'],boot=identity['boot'],binding=binding,ep=group['ep'],
                encoding=encoding,expert_count=n,layers=facts)
    return dict(data,sha256=fingerprint(data))

def routed_snapshot_limit(census, rows, mode):
    """Cross-check physical stores against verified per-layer owner receipts.

    A bound on all routed experts only. Even a complete, small set is not
    a supported undo path, a memory reservation or a whole-model budget.
    """
    from .service_expert_ownership import natural, require
    from .service_expert_domain import proposal_spec, verify_sizes, W4_CODE
    from .environment import fingerprint

    out=dict(scope='ROUTED_EXPERTS_ONLY',mode=mode,complete=False,
             selected_strategy=None,headroom_verified=False,write_authorized=False,
             control_enabled=False,recovery_proven=False,all_workers_bytes=None)
    try:
        experts=census.get('expert_inventory') or {}
        fields=experts.get('operands') or {}
        require(experts.get('complete') is True and fields.get('complete') is True
                and fields['layers'] and len(fields['layers'])==experts['declared']
                and not fields['unresolved'],'EP_SNAPSHOT_INCOMPLETE')
        order=census['ep']
        require([r['rank'] for r in fields['by_owner']]==order
                and len({r['rank'] for r in rows})==len(rows)==len(order)
                and {r['rank'] for r in rows}==set(order),'EP_SNAPSHOT_MEMBERS')
        encoding=experts['encoding']
        if mode=='weight':
            name=W4_CODE if encoding=='W4A8_DYNAMIC' else 'b3.row2.weight_requant'
            kind='weight'
        else:
            require(mode=='weight_scale','EP_SNAPSHOT_MODE')
            name='b3.row21.weight_scale_corruption'
            kind='scale'
        spec,_=proposal_spec(name,encoding)
        by_rank={r['rank']:r for r in rows}
        roots={r['rank']:r for r in experts['workers']}
        workers=[]
        for item in fields['by_owner']:
            rank=item['rank']
            row=by_rank[rank]
            record=row['projection_inventory']
            facts=record['expert_slots']
            root=roots[rank]
            require(row['boot']==root['boot']==facts['boot'] and row['run']==census['run']
                    and root['binding']==facts['binding']==record['binding']
                    and root['digest']==facts['sha256']==fingerprint(
                        {k:v for k,v in facts.items() if k!='sha256'})
                    and facts['rank']==rank and facts['ep']==order and facts['encoding']==encoding,
                    'EP_SNAPSHOT_IDENTITY')
            physical=record.get('expert_storage') or {}
            require(physical.get('layers')==fields['layers'] and physical['unresolved']==[]
                    and physical['actual_readers_proven'] is physical['executable']
                    is physical['qualification_granted'] is False,'EP_SNAPSHOT_STORAGE')
            extents={'weight':Counter(),'weight_scale':Counter()}
            for fact in facts['layers']:
                verify_sizes(fact,extents=extents)
            sizes=extents[mode]
            obs=physical[mode]
            size,objects,largest,oversized=(obs[k] for k in
                    ('resident_bytes','allocations','largest','oversized'))
            require(all(map(natural,(size,objects,largest,oversized,obs['rank_excess'],
                            obs['shared_with_other_roles'])))
                    and objects==item[kind+'_objects']==sum(sizes.values())>0
                    and size==item[kind+'_bytes']==sum(n*k for k,n in sizes.items())>0
                    and largest==max(sizes)
                    and oversized==sum(n for k,n in sizes.items() if k>OBJECT[mode])
                    and obs['object_limit']==OBJECT[mode] and obs['rank_limit']==BUDGET[mode]
                    and obs['rank_excess']==max(0,size-BUDGET[mode])
                    and obs['shared_with_other_roles']==0,'EP_SNAPSHOT_EXTENT')
            reasons=[]
            if oversized:
                reasons.append('OBJECT_LIMIT')
            if size>BUDGET[mode]:
                reasons.append('SET_LIMIT')
            workers.append(dict(rank=rank,objects=objects,largest=largest,oversized=oversized,
                                resident_bytes=size,reasons=reasons,
                                by_size=[dict(bytes=k,objects=n) for k,n in sorted(sizes.items())]))
        out.update(complete=True,encoding=encoding,name=name,gain=spec.gain,version=spec.version,
                   workers=workers,object_limit=OBJECT[mode],rank_limit=BUDGET[mode],
                   all_workers_bytes=sum(w['resident_bytes'] for w in workers),
                   logical_projections=fields['logical_projections'],
                   static_status='LIMIT_EXCEEDED' if any(w['reasons'] for w in workers)
                                 else 'WITHIN_STATIC_LIMITS')
    except (ValueError,TypeError,KeyError,IndexError) as exc:
        out.update(static_status='UNVERIFIED',reason=str(exc)[:128])
    return out
