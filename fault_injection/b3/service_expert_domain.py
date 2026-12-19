"""Physical scope of the two persistent operations on whole, owner-local experts.

The installed adapter verifies the post-load tensors. A manifest key is not a
writer. A list of private clones and a list of slices have different write sets.
No tensor data, address or recovery authority is carried in the report.
"""
from dataclasses import dataclass

from .service_expert_ownership import natural, require


@dataclass(frozen=True)
class Domain:
    projection: str
    slots: int
    channels: int
    weights: tuple
    scales: tuple
    views: tuple
    group: object = None

    @property
    def components(self):
        return ('gate', 'up') if self.projection=='w13' else ('down',)

    def inspect_weights(self, active, offset, *, maximum_bytes):
        """One computation per backing, excluding MegaMoE aliases and biases."""
        from .service_persistent_write import Offset, inspect_allocation
        require(type(offset) is Offset and offset.bits==(4 if self.group is None else 8),
                'EP_WEIGHT_ENCODING')
        return {key:inspect_allocation(active[key],offset,maximum_bytes=maximum_bytes)
                for key in self.weights}

    def scale_targets(self, active, *, gain):
        """Build host targets for a complete, drained domain. Never reduce TP shards here."""
        if self.group is not None:
            from .service_expert_w8 import targets
            return targets(self.group, active, gain=gain)
        from .service_expert_encoding import channel_groups, peak_target, scale_floats, scale_words
        key, = self.scales
        gate = self.projection=='w13'
        expected = (self.slots, self.channels) if gate else (self.slots, 1, self.channels)
        source = scale_floats(active[key])
        require(tuple(source.shape)==expected, 'EP_WORD_LAYOUT')
        peak = channel_groups(source, gate_up=gate).amax(-1)
        return {key:scale_words(peak_target(source, peak, gate_up=gate, gain=gain))}

    def check_call(self, fields, weights, scales, *, fused, mega=False, bias=None):
        """Verify argument identity and protected W4 bias at the selected GMM call."""
        if self.group is not None:
            require(bias is None, 'EP_W8_BIAS')
            self.group.check_arguments(fields, weights, scales, fused=fused, mega=mega)
            return
        require(fused is False and mega is False, 'EP_W4_READER')
        from .service_projection_binding import layout
        for arg, names in ((weights,self.weights), (scales,self.scales),
                           (bias,(self.projection+'_scale_bias',))):
            require(type(arg) in (list,tuple) and len(arg)==1
                    and layout(arg[0])==layout(fields[names[0]]), 'EP_W4_ARGUMENT')


def owner_domains(form, slots, hidden, inner, groups=None):
    """Called after W4 dimensions or W8 describe and the owner map have been checked."""
    require(all(natural(i) and i for i in (slots,hidden,inner)), 'EP_DOMAIN_SIZE')
    if form=='packed_w4':
        require(groups is None, 'EP_W4_DOMAIN')
        return tuple(Domain(role,slots,c,(role+'_weight',),(role+'_weight_scale',),())
                     for role,c in (('w13',2*inner),('w2',hidden)))
    require(form in ('stacked','mega_views','listed') and groups is not None, 'EP_DOMAIN_FORM')
    out=[]
    for group, role, channels in zip(groups,('w13','w2'),(2*inner,hidden),strict=True):
        require(group.projection==role and group.slots==slots and group.channels==channels
                and bool(group.aliases)==(form=='mega_views'), 'EP_W8_DOMAIN')
        views=tuple(k for entries in group.aliases for k in entries)
        out.append(Domain(role,slots,channels,group.weight,group.scales(),views,group))
    return tuple(out)


def storage_proof(domains, fields):
    """Measure exact complete physical backings, once, with no weight transfer."""
    from .service_expert_storage import field_kind
    seen=set()
    covered=set()
    actual={}
    for obj in domains:
        groups = obj.group
        sizes=[]
        for kind,names in (('weight',obj.weights), ('weight_scale',obj.scales)):
            size=0
            for key in names:
                value=fields[key]
                buf=value.untyped_storage()
                stamp=(value.device,buf.data_ptr())
                require(field_kind(key)==kind and key not in covered and buf.data_ptr()
                        and stamp not in seen and not value.storage_offset() and value.is_contiguous()
                        and buf.nbytes()==value.numel()*value.element_size(), 'EP_WRITER_ALIAS')
                covered.add(key)
                seen.add(stamp)
                size+=buf.nbytes()
            sizes.append(size)
        # describe() has already proven the slot order and strides of MegaMoE views.
        for key in obj.views:
            v=fields[key]
            require(key not in covered and (v.device,v.untyped_storage().data_ptr()) in seen,
                    'EP_VIEW_BACKING')
            covered.add(key)
        actual[obj.projection]=dict(weight_bytes=sizes[0],scale_bytes=sizes[1],
                weight_objects=len(obj.weights),scale_objects=len(obj.scales),views=len(obj.views),
                fp32=bool(groups and groups.mirror),fused=bool(groups and groups.fused))
    for key,value in fields.items():
        if key not in covered and value.numel():
            require(field_kind(key)=='protected'
                    and (value.device,value.untyped_storage().data_ptr()) not in seen, 'EP_AUXILIARY')
    return actual


def verify_sizes(fact):
    """Reconcile the two measured groups against the declared channel geometry.

    Independent of the device module. This is neither a giant snapshot budget
    nor proof that a listed consumer executed.
    """
    form=fact['storage_form']
    slots,h,m=fact['slots'],fact['hidden'],fact['intermediate']
    require(form in ('packed_w4','stacked','listed','mega_views')
            and all(natural(v) and v>0 for v in (slots,h,m)), 'EP_FIELD_GEOMETRY')
    packed=form=='packed_w4'
    listed=form=='listed'
    aliases=form=='mega_views'
    data=fact['operands']
    require(set(data)=={'w13','w2'}, 'EP_FIELD_SET')
    count=slots if listed else 1
    for key,k,c in (('w13',h,2*m), ('w2',m,h)):
        row=data[key]
        fp32,fused=row['fp32'],row['fused']
        require(type(fp32) is type(fused) is bool and fused==data['w13']['fused']
                and (not packed or not (fp32 or fused) and m%4==h%8==0)
                and (not aliases or fused) and (key=='w13' or not fp32)
                and (packed or aliases or key!='w13' or fp32), 'EP_FIELD_COPY')
        base=not packed and not (listed and key=='w13')
        copies=int(packed)+int(base)+int(fp32)+int(fused)
        expected=dict(weight_bytes=slots*k*c//(2 if packed else 1),
                      scale_bytes=slots*c*(8 if packed else 2*base+4*fp32+8*fused),
                      weight_objects=count,scale_objects=count*copies,views=2*slots if aliases else 0)
        require(set(row)==set(expected)|{'fp32','fused'} and
                all(natural(row[k]) and row[k]==n for k,n in expected.items()), 'EP_FIELD_SIZE')
    return {k:sum(row[k] for row in data.values()) for k in expected}
