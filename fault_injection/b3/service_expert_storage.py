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