"""Physical scope of the two persistent operations on whole, owner-local experts.

The installed adapter verifies the post-load tensors. A manifest key is not a
writer. A list of private clones and a list of slices have different write sets.
No tensor data, address or recovery authority is carried in the report.
"""
from dataclasses import dataclass

from .service_expert_ownership import natural, require
from .service_persistent_plan import check_ranges, check_write_scope
from .service_quant_roles import W4_CODE, signed_offset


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

    def _scale_slot(self, slot):
        """Narrow all derived fields together. W13 gate and up remain separate domains."""
        from dataclasses import replace
        group=self.group
        if group is None:
            return replace(self,slots=1)
        def local(keys):
            if keys and '_list.' in keys[0]:
                require(len(keys)==self.slots and keys[slot].endswith('_list.'+str(slot)),
                        'EP_LOCAL_LIST')
                return (keys[slot],)
            require(len(keys)<=1,'EP_LOCAL_STACK')
            return keys
        one=replace(group,slots=1,base=local(group.base),mirror=local(group.mirror),
                    fused=local(group.fused))
        return replace(self,slots=1,scales=one.scales(),group=one)

    def scale_views(self, active, *, payload_limit):
        """Yield exact scale slices for one expert, including all writer copies.

        Use only after checking the pinned owner, its full field closure and
        dense scale storage. The limit is the original payload for a single
        set of scale copies. It is not a bound for total process memory.
        """
        import torch
        require(natural(payload_limit) and payload_limit>0 and self.slots>0,'EP_SCALE_PAYLOAD')
        for key in self.scales:
            tensor=active[key]
            require(tensor.is_contiguous() and not tensor.requires_grad and
                    not tensor.storage_offset() and tensor.device.type in ('cpu','npu')
                    and tensor.numel()==self.channels*(1 if '_list.' in key else self.slots)
                    and tensor.untyped_storage().nbytes()==tensor.numel()*tensor.element_size(),
                    'EP_DENSE_SCALE')
            if tensor.device.type=='npu':
                import torch_npu
                require(int(torch_npu.get_npu_format(tensor))==2,'EP_SCALE_FORMAT')
        for i in range(self.slots):
            one=self._scale_slot(i)
            require(sum(active[k].element_size()*self.channels for k in one.scales)<=payload_limit,
                    'EP_SCALE_PAYLOAD')
            views={}
            for key in one.scales:
                value=active[key]
                if '_list.' in key:
                    require(value.shape==(self.channels,), 'EP_SCALE_SHAPE')
                    views[key]=value
                elif self.group is not None and value.dtype==torch.int64:
                    require(value.shape==(self.slots*self.channels,), 'EP_SCALE_SHAPE')
                    views[key]=value.narrow(0,i*self.channels,self.channels)
                else:
                    shape=((self.slots,1,self.channels) if self.group is None and self.projection=='w2'
                           else (self.slots,self.channels))
                    require(tuple(value.shape)==shape, 'EP_SCALE_SHAPE')
                    views[key]=value.narrow(0,i,1)
            yield i,one,views

    def scale_parts(self, active, *, gain, payload_limit):
        """Reconstruct the proposed values from a complete live slot."""
        for i,one,views in self.scale_views(active,payload_limit=payload_limit):
            original={k:v.detach().cpu() for k,v in views.items()}
            target=one.scale_targets(original,gain=gain)
            require(set(target)==set(original) and all(target[k].dtype==v.dtype and
                    target[k].shape==v.shape for k,v in original.items()),'EP_SCALE_TARGETS')
            yield i,views,original,target
            del original,target,views

    def inspect_scales(self, active, *, gain, payload_limit):
        """Hash every physical representation in slot order. Do not count view aliases."""
        from hashlib import sha256
        import torch
        states={k:(sha256(),sha256()) for k in self.scales}
        counts={k:0 for k in self.scales}
        for slot,_,before,after in self.scale_parts(active,gain=gain,payload_limit=payload_limit):
            for k,value in before.items():
                source,target=states[k]
                source.update(value.view(torch.uint8).numpy())
                target.update(after[k].view(torch.uint8).numpy())
                counts[k]+=value.numel()
        report={}
        for k,(source,target) in states.items():
            require(counts[k]==active[k].numel() and source.digest()!=target.digest(),
                    'EP_SCALE_COVERAGE')
            report[k]=dict(elements=counts[k],nbytes=counts[k]*active[k].element_size(),
                           before=source.hexdigest(),target=target.hexdigest())
        return report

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
    ranges=[]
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
                ranges.append((str(value.device),buf.data_ptr(),buf.nbytes(),True))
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
            buf=value.untyped_storage()
            require(field_kind(key)=='protected'
                    and (value.device,buf.data_ptr()) not in seen, 'EP_AUXILIARY')
            ranges.append((str(value.device),buf.data_ptr(),buf.nbytes(),False))
    check_ranges(ranges)
    return actual


def check_owner_ranges(cache, selected, mode):
    """Whole expert backings only. Storage proof validates in-layer aliases."""
    from .service_expert_storage import field_kind
    keys=[('experts',layer) for layer in selected]
    writers={(key,label) for key in keys for label,_,desc in cache.pins[key].pointers
             if desc[2] and field_kind(label)==mode}
    check_write_scope(cache.pins,writers)


def verify_sizes(fact, *, extents=None):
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
        words=[unit for unit,present in ((8,packed),(2,base),(4,fp32),(8,fused)) if present]
        bytes_per_weight=slots*k*c//(count*(2 if packed else 1))
        scales=[slots*c*unit//count for unit in words]
        expected=dict(weight_bytes=count*bytes_per_weight,scale_bytes=count*sum(scales),
                      weight_objects=count,scale_objects=count*len(scales),views=2*slots if aliases else 0)
        require(set(row)==set(expected)|{'fp32','fused'} and
                all(natural(row[k]) and row[k]==n for k,n in expected.items()), 'EP_FIELD_SIZE')
        if extents is not None:
            # A listed expert owns one backing per slot. Shared views add none.
            extents['weight'][bytes_per_weight]+=count
            for size in scales:
                extents['weight_scale'][size]+=count
    return {k:sum(row[k] for row in data.values()) for k in expected}


def proposal_spec(name, encoding):
    """Keep the signed INT4 offset distinct from INT8 and from requantization."""
    from .service_catalogue import CONTRACTS
    require(encoding in ('W4A8_DYNAMIC','W8A8_DYNAMIC'),'EP_SCOPE_ENCODING')
    if name=='b3.row21.weight_scale_corruption':
        return CONTRACTS[name],None
    if name==W4_CODE:
        require(encoding=='W4A8_DYNAMIC','EP_NOT_PACKED_W4')
        return signed_offset(name)
    require(name=='b3.row2.weight_requant','EP_OPERATION')
    require(encoding=='W8A8_DYNAMIC','EP_W4_SEPARATE_CONTRACT')
    return signed_offset(name)


def inspect_owner(cache,runner,identity,epoch,*,expected,name,operation,payload_limit,layers=None):
    """Numerical preflight of an entire EP owner's portion of the selected layers.

    This is a separate drained pass, never part of startup, list or inference.
    Return commitments only. No backup, permission to write or grant of recovery.
    The controller must reconcile the placement with all other owners.
    """
    from dataclasses import asdict
    from .environment import fingerprint
    from .service_expert_storage import _slot_fact
    from .service_persistent_write import Offset

    require(type(operation) is str and operation and type(payload_limit) is int and payload_limit>0,
            'EP_OPERATION')
    encoding,=cache.expert_formats
    spec,bits=proposal_spec(name,encoding)
    weight=spec.mode=='weight'
    # Bind to the phase's approved all-role inventory. No fallback to whichever
    # subset happened to match the current model on this particular Worker.
    current=cache.view(runner,identity,epoch)
    replica=identity['replica']
    rank=identity['rank']
    declared=sorted(layer for role,layer in cache.logical if role=='experts')
    full=layers is None
    selected=declared if full else layers
    require(type(selected) in (tuple,list) and selected and all(map(natural,selected))
            and list(selected)==sorted(set(selected)) and set(selected)<=set(declared),'EP_SELECTION')
    data={k:v for k,v in expected.items() if k!='sha256'}
    require(fingerprint(data)==expected['sha256'] and current['binding']==data['binding']
            and data['rank']==rank==replica['rank'] and identity['boot']==data['boot']
            and data['ep']==replica['ep']==identity['ep'] and data['encoding']==encoding
            and declared==[r['layer'] for r in data['layers']],'EP_STALE_INVENTORY')
    rows={r['layer']:r for r in data['layers']}
    cfg=runner.vllm_config.model_config.hf_text_config
    hidden=cache.geometry['hidden_size']
    experts=cache.geometry['num_experts' if cache.profile=='q4' else 'n_routed_experts']
    inner=cfg.moe_intermediate_size
    require(data['expert_count']==experts,'EP_LOGICAL_COUNT')
    def check(layer):
        key='experts',layer
        require(cache.aliases.get(key)=={key} and key in cache.pins, 'EP_UNBOUND_OR_SHARED')
        pin=cache.pins[key]
        pin.check_live(cache.model,cache.prefix)
        slot=_slot_fact(pin,replica,experts,hidden,inner,encoding)
        require('operands' in slot and fingerprint(dict(slot,layer=layer))==fingerprint(rows[layer]),
                'EP_FIELD_DRIFT')
        return pin,slot

    # Even a late unbound role must fail before reading the first scale.
    verified={layer:check(layer) for layer in selected}
    check_owner_ranges(cache,selected,spec.mode)
    result=[]
    for layer,(pin,slot) in verified.items():
        form=slot['storage_form']
        from .service_expert_w8 import describe
        groups=describe(pin) if encoding=='W8A8_DYNAMIC' else None
        domains=owner_domains(form,slot['slots'],hidden,inner,groups)
        active={k:x for k,x,_ in pin.pointers}
        records={}
        for domain in domains:
            part=slot['operands'][domain.projection]
            if weight:
                offset=Offset(bits,spec.gain)
                require(payload_limit>=min(65536,part['weight_bytes']//part['weight_objects']),
                        'EP_CODE_PAYLOAD')
                fields={k:asdict(v) for k,v in domain.inspect_weights(active,offset,
                         maximum_bytes=part['weight_bytes']//part['weight_objects']).items()}
            else:
                fields=domain.inspect_scales(active,gain=spec.gain,payload_limit=payload_limit)
            kind='weight' if weight else 'scale'
            require(len(fields)==part[kind+'_objects'] and sum(v['nbytes'] for v in fields.values())
                    ==part[kind+'_bytes'],'EP_PROPOSAL_EXTENT')
            records[domain.projection]=fields
        result.append(dict(layer=layer,physical_ids=slot['physical_ids'],fields=records))
    cache.check_generation(runner,identity,epoch)
    for layer in selected:
        check(layer)
    report=dict(name=name,mode=spec.mode,gain=spec.gain,version=spec.version,operation=operation,
                run=replica['run'],rank=rank,boot=identity['boot'],binding=current['binding'],
                inventory=expected['sha256'],manifest=current['manifest'],encoding=encoding,
                all_expert_layers=full,records=result,write_authorized=False,actual_consumption=None)
    return dict(report,sha256=fingerprint(report))
