"""W8 routed FFN. Relate logical projections, stored scales and consumed copies.

No enable or backup operation lives here. The metadata pass never reads a
tensor value. Target reconstruction takes only caller-supplied CPU copies.
"""
from dataclasses import dataclass

import torch

from .service_expert_encoding import channel_groups, peak_target, scale_floats, scale_words
from .service_projection import require
from .service_snapshot_budget import OBJECT, BUDGET


@dataclass(frozen=True)
class Group:
    projection: str
    slots: int
    channels: int
    weight: tuple
    base: tuple
    mirror: tuple
    fused: tuple
    aliases: tuple

    def scales(self):
        return self.base+self.mirror+self.fused

    def readers(self, *, fused, mega=False):
        """Resolve a specific observed branch. A missing copy cannot fall back."""
        require(type(fused) is type(mega) is bool and (not mega or fused),'W8_BRANCH')
        if mega and self.aliases:
            return self.aliases
        if mega:
            require(self.weight[0].startswith(self.projection+'_weight_list.'),'W8_MEGA_MISSING')
        reader=self.fused if fused else self.mirror if self.projection=='w13' else self.base
        require(reader and len(self.weight)==len(reader),'W8_READER_MISSING')
        return self.weight,reader

    def check_arguments(self, fields, weights, scales, *, fused, mega=False):
        """Check identity, original storage, order and views on an actual list input."""
        for names,values in zip(self.readers(fused=fused,mega=mega),(weights,scales),strict=True):
            require(type(values) in (tuple,list) and len(values)==len(names),'W8_ARITY')
            for name,value in zip(names,values,strict=True):
                expected=fields[name]
                require(isinstance(value,torch.Tensor) and value.device==expected.device
                        and value.dtype==expected.dtype and value.shape==expected.shape
                        and value.stride()==expected.stride()
                        and value.storage_offset()==expected.storage_offset()
                        and value.untyped_storage().data_ptr()==expected.untyped_storage().data_ptr(),
                        'W8_OPERAND_'+name)


def _array(fields, name, count):
    labels=tuple(f'{name}_list.{i}' for i in range(count))
    if name in fields:
        return (name,)
    if labels[0] in fields:
        require(all(k in fields for k in labels),'W8_LIST_GAP_'+name)
        return labels
    return ()


def describe(pin):
    """Identify stacked, per-expert clones or MegaMoE views from a pinned generation."""
    values={name:value for name,value,_ in pin.pointers}
    require(len(values)==len(pin.pointers) and pin.role=='experts','W8_PIN')
    require(not any(k.startswith(('w13_scale_bias','w2_scale_bias')) for k in values),
            'W8_WEIGHT_KIND')
    stacked=values.get('w13_weight')
    if stacked is not None:
        require(stacked.ndim==3,'W8_WEIGHT_SHAPE')
        n,h,c=stacked.shape
    else:
        n=sum(k.startswith('w13_weight_list.') for k in values)
        lead=values.get('w13_weight_list.0')
        require(n and lead is not None and lead.ndim==2,'W8_LIST')
        h,c=lead.shape
    require(n>0 and h>0 and c>0 and c%2==0,'W8_GEOMETRY')
    stores=set()
    names=set()
    groups=[]
    def unique(labels, shape, dtype, *, flat=False):
        require(len(labels)==(1 if stacked is not None else n),'W8_STORAGE_FORM')
        for key in labels:
            obj=values[key]
            dims=(n,*shape) if stacked is not None else shape
            if flat and stacked is not None:
                dims=(n*shape[-1],)
            backing=obj.untyped_storage()
            token=(obj.device,backing.data_ptr())
            require(obj.dtype==dtype and obj.shape==dims and obj.is_contiguous() and
                    not obj.requires_grad and obj.storage_offset()==0 and not obj.is_meta
                    and obj.numel()*obj.element_size()==backing.nbytes() and token not in stores,
                    'W8_STORAGE_'+key)
            stores.add(token)
            names.add(key)
    for role,alias,inner,outer in (('w13','w1',h,c),('w2','w2',c//2,h)):
        weights=_array(values,role+'_weight',n)
        base=_array(values,role+'_weight_scale',n)
        mirror=_array(values,role+'_weight_scale_fp32',n)
        fused=_array(values,'fused_'+alias+'_scale',n)
        mega_w=_array(values,'cann_mega_moe_'+role+'_weight',n)
        mega_s=_array(values,'cann_mega_moe_fused_'+alias+'_scale',n)
        unique(weights,(inner,outer),torch.int8)
        if role=='w2' or stacked is not None:
            unique(base,(outer,),torch.bfloat16)
        else:
            require(not base,'W8_UNKNOWN_BASE')
        if role=='w13' and (mirror or not mega_w):
            unique(mirror,(outer,),torch.float32)
        else:
            require(not mirror,'W8_UNKNOWN_COPY')
        if fused:
            unique(fused,(outer,),torch.int64,flat=True)
        require(bool(mega_w)==bool(mega_s),'W8_MEGA_PAIR')
        if mega_w:
            require(stacked is not None and fused,'W8_MEGA_BACKING')
            for aliases,ref in ((mega_w,values[weights[0]]),(mega_s,values[fused[0]].view(n,-1))):
                for label,expected in zip(aliases,ref.unbind(0),strict=True):
                    obj=values[label]
                    require(obj.device==expected.device and obj.dtype==expected.dtype and
                            obj.shape==expected.shape and obj.stride()==expected.stride() and
                            obj.storage_offset()==expected.storage_offset() and
                            obj.untyped_storage().data_ptr()==expected.untyped_storage().data_ptr(),
                            'W8_SLOT_ALIAS')
                    names.add(label)
        groups.append(Group(role,n,outer,weights,base,mirror,fused,(mega_w,mega_s) if mega_w else ()))
    gate,down=groups
    require(bool(gate.fused)==bool(down.fused) and bool(gate.aliases)==bool(down.aliases),
            'W8_FUSION_PAIR')
    protected={'ascend_expert_map','w13_weight_offset','w2_weight_offset',
               'fused_w1_scale_bias.0','fused_w2_scale_bias.0'}
    require(set(values)-names<=protected,'W8_UNTRACKED')
    for key in set(values)-names:
        x=values[key]
        require((x.device,x.untyped_storage().data_ptr()) not in stores,'W8_PROTECTED_ALIAS')
        if key.startswith('fused_'):
            require(x.numel()==0 and x.dtype==torch.float32 and x.device.type=='cpu','W8_BIAS')
    return gate,down


def scope(cache):
    """Diagnostics for the whole declared W8 expert scope, including unresolved layers."""
    issues=[]
    groups=[]
    weights=[]
    scales=[]
    for key in cache.logical:
        if key[0]!='experts':
            continue
        pin=cache.pins.get(key)
        if pin is None or cache.aliases[key]-{key}:
            issues.append(dict(layer=key[1],reason='MISSING_OR_CROSS_LAYER_ALIAS'))
            continue
        try:
            gate,down=describe(pin)
        except (TypeError,ValueError,RuntimeError) as exc:
            issues.append(dict(layer=key[1],reason=str(exc)[:120]))
            continue
        fields={k:v for k,v,_ in pin.pointers}
        for target,get in ((weights,lambda g:g.weight),(scales,lambda g:g.scales())):
            target.extend(fields[k].untyped_storage().nbytes() for g in (gate,down) for k in get(g))
        groups.append(dict(layer=key[1],slots=gate.slots,channels=[gate.channels,down.channels],
                           listed=not gate.base,fp32=bool(gate.mirror),
                           int64=bool(gate.fused),mega_aliases=bool(gate.aliases)))
    def totals(mode,sizes):
        return dict(bytes=sum(sizes),objects=len(sizes),
                    oversized=sum(n>OBJECT[mode] for n in sizes),
                    rank_excess=max(0,sum(sizes)-BUDGET[mode]))
    return dict(layers=groups,issues=issues,weight=totals('weight',weights),
                weight_scale=totals('weight_scale',scales),actual_readers_proven=False,
                executable=False,qualification_granted=False)


def targets(group, images, *, gain):
    """Reference from captured host originals for an unsplit physical expert.

    Reject stale copies. Preserve each original representation and shape.
    The two W13 halves use their own projection peak within each expert.
    """
    n,c=group.slots,group.channels
    require(all(images[k].device.type=='cpu' and images[k].is_contiguous()
                for k in group.scales()),'W8_HOST_REFERENCE')
    def matrix(keys,dtype):
        require(all(images[k].dtype==dtype for k in keys),'W8_SCALE_TYPE')
        expected=(c,) if keys[0].endswith('_list.0') else (n*c,) if dtype==torch.int64 else (n,c)
        require(all(images[k].shape==expected for k in keys),'W8_SCALE_SHAPE')
        return torch.cat([images[k].view(-1) for k in keys]).view(n,c)
    if group.base:
        base=matrix(group.base,torch.bfloat16)
    else:
        base=matrix(group.mirror,torch.float32).bfloat16()
    floating=base.float()
    if group.mirror:
        require(torch.equal(matrix(group.mirror,torch.float32),floating),'W8_DERIVED_FP32')
    if group.fused:
        require(torch.equal(scale_floats(matrix(group.fused,torch.int64)),floating),'W8_DERIVED_WORDS')
    split=group.projection=='w13'
    peak=channel_groups(base,gate_up=split).amax(-1).float()
    changed=peak_target(base,peak,gate_up=split,gain=gain)
    result={}
    for keys,value in ((group.base,changed),(group.mirror,changed.float()),
                       (group.fused,scale_words(changed.float()) if group.fused else None)):
        if keys:
            for key,part in zip(keys,value.chunk(len(keys),dim=0),strict=True):
                result[key]=part.view_as(images[key])
    return result
